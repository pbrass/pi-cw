"""Estimate streaming accuracy on mixtures of off-air Morse excerpts.

    python fetch.py fast --data ../data
    python overlays.py --data ../data --counts 1 4 8 12 16 --json results.json

Source: parsimo2010/cw-morse1, revision and SHA-256 checks in fetch.py.
The 313 verified excerpts at >=60 estimated character WPM are from HELD,
a single HDSDR capture in the publisher's train split excluded from both
training pipelines. They may be correlated. See EVALUATION.md for terms.
Install training-requirements.txt for the Parquet reader and benchmark helpers.

Each virtual station plays a different sequence of whole clips. This simulates
simultaneity and equalizes levels. It does not measure reception of a live band,
independent operators, or a realistic distribution of signal strengths. Each
clip retains in-band noise, fading, timing and tuning error. Gaps are digital
silence lasting 0.6 s. The first clip starts 0.15–0.75 s into the recording.
The reference inserts one space between clips, counting spaces in CER.
Lower station counts use the first streams of the same shuffled pool, retuned
to cover the band. A station can contain several operators. Scoring matches
one track ID per station within 25 Hz and charges for extra tracks.
Wall and CPU columns are seconds consumed per audio second. Peak memory
includes Parquet loading and mixture generation.
The --accelerate flag compresses the complete baseband streams, including
the silence, by a factor of 1.5 before remixing. This is a stress test with
artificially fast timing. It broadens the signal and its noise by 50%.
Only the mixed PCM reaches the receiver. The JSON contains no audio or text.
"""

import argparse
import json
import os
from pathlib import Path

if __name__ == "__main__":
    for name in (
        "OPENBLAS_NUM_THREADS",
        "OMP_NUM_THREADS",
        "MKL_NUM_THREADS",
        "BLIS_NUM_THREADS",
        "VECLIB_MAXIMUM_THREADS",
    ):
        os.environ[name] = "1"

    from check_deps import require

    require("numpy", "scipy", "pyarrow", "rapidfuzz", models=True)

import numpy as np
from scipy import signal

from capacity import MAX_CER, RATE, TOLERANCE, measure, score
from fetch import HELD, REV, SETS
from key_edit import weight_flags
from radio import RATE as SOURCE_RATE
from radio import clip_pcm
from stream import StreamDecoder

SOURCE_HZ = 700
CUTOFF = 225
GAP = 0.6
CHANNELS = 48
STEP = 1.0
LOW, HIGH = 300, 4600
# Single-stage complex low-pass and 8 -> 12 kHz conversion. resample_poly
# applies the FIR at 24 kHz, centered, with zero extension at clip edges.
TAPS = signal.firwin(1201, CUTOFF, fs=SOURCE_RATE * 3, window=("kaiser", 8.0))


def load_clips(root):
    """Apply benchmark.py's fast split and keep the source tempo for reporting."""
    import pyarrow.parquet as pq

    from benchmark import normalize

    clips = {}
    columns = ["clip_id", "recording", "verified", "character_wpm", "text", "wav_bytes"]
    for file in SETS["fast"]:
        for batch in pq.ParquetFile(root / file).iter_batches(128, columns=columns):
            for r in batch.to_pylist():
                if r["recording"] != HELD or not r["verified"] or not r["text"]:
                    continue
                wpm = r["character_wpm"]
                if wpm is not None and wpm >= 60:
                    clips[r["clip_id"]] = (
                        normalize(r["text"]),
                        wpm,
                        clip_pcm(r["wav_bytes"]),
                    )
    if len(clips) != 313:
        raise ValueError(
            f"Expected 313 unique held clips, got {len(clips)}. Run fetch.py fast."
        )
    return [clips[k] for k in sorted(clips)]


def baseband(x):
    """Translate fixed 700 Hz to DC without estimating or correcting pitch.

    The ±225 Hz low-pass retains the nominal 450 Hz source bandwidth and
    suppresses the image at -1400 Hz. A 2 ms cosine taper limits splice clicks.
    Normalize complex RMS over the entire clip, preserving within-clip dynamics.
    """
    z = x * np.exp((-2j * np.pi * SOURCE_HZ / SOURCE_RATE) * np.arange(len(x)))
    z = signal.resample_poly(z, 3, 2, window=TAPS)
    ramp = np.hanning(2 * round(0.002 * RATE))[: round(0.002 * RATE)]
    z[: len(ramp)] *= ramp
    z[-len(ramp) :] *= ramp[::-1]
    rms = np.sqrt(np.mean(np.abs(z) ** 2))
    if not np.isfinite(rms) or rms == 0:
        raise ValueError("Invalid or silent source clip")
    return (z / rms).astype(np.complex64)


def pack(clips, count, seconds=30, seed=42):
    """Seeded first-fit without replacement. Smaller sweeps reuse the same prefix."""
    if not 1 <= count <= CHANNELS or not np.isfinite(seconds) or seconds <= 0:
        raise ValueError(f"Choose 1–{CHANNELS} stations and a positive finite duration")
    rng = np.random.default_rng(seed)
    order = rng.permutation(len(clips)).tolist()
    samples = round(seconds * RATE)
    lengths = [(len(x) * 3 + 1) // 2 for _, _, x in clips]
    if (
        samples * count
        > sum(lengths) + len(clips) * round(GAP * RATE) + count * 2 * RATE
    ):
        raise ValueError("Insufficient source audio. Reduce station count or duration.")
    stations = []
    for _ in range(count):
        z = np.zeros(samples, np.complex64)
        start = round(rng.uniform(0.15, 0.75) * RATE)
        words, durations, speeds = [], [], []
        while True:
            room = samples - start - round(0.3 * RATE)
            index = next((i for i in order if lengths[i] <= room), None)
            if index is None:
                break
            order.remove(index)
            text, speed, x = clips[index]
            stop = start + lengths[index]
            z[start:stop] = baseband(x)
            words.append(text)
            speeds.append(speed)
            durations.append(lengths[index])
            start = stop + round(GAP * RATE)
        if not words or (not order and room > RATE):
            raise ValueError(
                "Cannot fill the requested streams with distinct whole clips"
            )
        info = {
            "text": " ".join(words),
            "clips": len(words),
            "clip_s": sum(durations) / RATE,
            "wpm": float(np.average(speeds, weights=durations)),
            "wpm_min": min(speeds),
            "wpm_max": max(speeds),
        }
        stations.append((z, info))
    return stations


def accelerate(stations):
    """Retain identical source excerpts and text at 1.5 times playback speed."""
    updated = []
    for z, label in stations:
        info = dict(label)
        for key in ("wpm", "wpm_min", "wpm_max"):
            info[key] *= 1.5
        info["clip_s"] /= 1.5
        updated.append((signal.resample_poly(z, 2, 3), info))
    return updated


def mix(stations):
    """Translate each station to its nominal frequency, sum and scale to 95% peak."""
    count = len(stations)
    centers = np.linspace(LOW, HIGH, count) if count > 1 else [(LOW + HIGH) / 2]
    pcm = np.zeros(len(stations[0][0]), np.float64)
    phase = (2j * np.pi / RATE) * np.arange(len(pcm))
    labels = []
    for hz, (z, info) in zip(centers, stations):
        pcm += (z * np.exp(hz * phase)).real
        labels.append(dict(hz=float(hz), **info))
    pcm *= 0.95 / np.max(np.abs(pcm))
    return pcm.astype(np.float32), labels


def evaluate(stations, baseline=False, force_edit=False):
    pcm, labels = mix(stations)
    decoder = StreamDecoder(
        RATE, channels=CHANNELS, step=STEP, baseline=baseline, force_edit=force_edit
    )
    rows, timing = measure(pcm, decoder, STEP)
    metrics = score(labels, rows)
    for station, info in zip(metrics["stations"], labels, strict=True):
        for field in ("clips", "clip_s", "wpm_min", "wpm_max"):
            station[field] = info[field]
    return dict(
        count=len(labels),
        clips=sum(r["clips"] for r in labels),
        clip_s=sum(r["clip_s"] for r in labels),
        **timing,
        **metrics,
    )


def main(argv=None):
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--counts", nargs="+", type=int, default=[1, 4, 8, 12, 16])
    parser.add_argument("--seconds", type=float, default=30)
    parser.add_argument(
        "--accelerate",
        action="store_true",
        help="Play packed baseband at 1.5x speed, shortening the specified duration by one third",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--json", type=Path, help="Write aggregate and per-station metrics"
    )
    weight_flags(parser)
    args = parser.parse_args(argv)
    if not all(1 <= c <= CHANNELS for c in args.counts):
        parser.error(f"Station counts must be in 1–{CHANNELS}")
    speedup = 1.5 if args.accelerate else 1.0
    config = {
        "baseline": args.baseline,
        "force_edit": args.force_edit,
        "source": "parsimo2010/cw-morse1",
        "revision": REV,
        "capture": HELD,
        "min_character_wpm": 60,
        "station_wpm": "clip-duration-weighted mean",
        "seed": args.seed,
        "seconds": args.seconds / speedup,
        "speedup": speedup,
        "gap_s": GAP / speedup,
        "source_hz": SOURCE_HZ,
        "cutoff_hz": CUTOFF,
        "band_hz": [LOW, HIGH],
        "rate": RATE,
        "channels": CHANNELS,
        "step": STEP,
        "match_hz": TOLERANCE,
        "max_cer": MAX_CER,
    }
    results = []
    try:
        stations = pack(
            load_clips(args.data), max(args.counts), args.seconds, args.seed
        )
        if args.accelerate:
            stations = accelerate(stations)
            print("Accelerated playback at 1.5x speed")
        print(" N  Clips   OK Lost Spur Edits/Chars     CER   Worst    Wall     CPU")
        for n in args.counts:
            r = evaluate(
                stations[:n], baseline=args.baseline, force_edit=args.force_edit
            )
            results.append(r)
            print(
                f"{n:2} {r['clips']:6} {r['valid']:4} {r['missing']:4} {r['spurious']:4} "
                f"{r['edits']:5}/{r['chars']:<5} {r['cer']:7.2%} {r['worst_cer']:7.2%} "
                f"{r['wall_rtf']:7.3f} {r['cpu_rtf']:7.3f}",
                flush=True,
            )
        if args.json:
            args.json.parent.mkdir(parents=True, exist_ok=True)
            args.json.write_text(
                json.dumps(
                    {"config": config, "results": results}, indent=2, allow_nan=False
                )
                + "\n"
            )
    except (OSError, ValueError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
