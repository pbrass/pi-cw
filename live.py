"""Decode many narrow CW signals from a single KiwiSDR receiver or PCM WAV."""

import argparse
import json
import os
import sys
import time
import wave
from contextlib import closing

if __name__ == "__main__":
    for var in (
        "OPENBLAS_NUM_THREADS",
        "MKL_NUM_THREADS",
        "OMP_NUM_THREADS",
        "BLIS_NUM_THREADS",
        "VECLIB_MAXIMUM_THREADS",
    ):
        os.environ[var] = "1"

from check_deps import RUNTIME, require
from key_edit import weight_flags


def wave_blocks(path, duration=None, realtime=False):
    import numpy as np

    with wave.open(str(path), "rb") as f:
        rate = f.getframerate()
        if f.getsampwidth() != 2 or f.getnchannels() not in (1, 2):
            raise ValueError("WAV replay needs mono or stereo signed PCM16")
        total = f.getnframes()
        if duration is not None:
            total = min(total, round(duration * rate))
        read = 0
        start = time.monotonic()
        while read < total:
            samples = (
                np.frombuffer(f.readframes(min(512, total - read)), dtype="<i2").astype(
                    "f"
                )
                / 32768
            )
            if not samples.size:
                break
            if f.getnchannels() == 2:
                samples = samples.reshape(-1, 2).mean(axis=1)
            read += len(samples)
            if realtime:
                time.sleep(max(0, start + read / rate - time.monotonic()))
            yield rate, samples, False


def display(rows, as_json, dial):
    for row in rows:
        if dial is not None:
            row["rf_khz"] = round(dial + row["hz"] / 1000, 5)
        if as_json:
            print(json.dumps(row, ensure_ascii=False), flush=True)
        else:
            tuning = (
                f"{row['rf_khz']:.4f} kHz"
                if dial is not None
                else f"{row['hz']:7.1f} Hz"
            )
            print(
                f"{row['at']:8.2f}s  #{row['track']:02d}  {tuning}  {row['wpm']:5.1f} WPM |{row['text']}",
                flush=True,
            )


def run(source, args):
    from stream import StreamDecoder

    decoder = None
    gaps = 0
    packets = 0
    peak = 0.0
    cpu = 0.0
    try:
        with closing(source):
            for rate, pcm, gap in source:
                if decoder is None:
                    decoder = StreamDecoder(
                        rate,
                        low=args.low,
                        high=args.high,
                        channels=args.channels,
                        separation=args.separation,
                        pitches=args.tones,
                        step=args.step,
                        history=args.history,
                        lag=args.lag,
                        wpm=args.wpm,
                        baseline=args.baseline,
                        force_edit=args.force_edit,
                    )
                    print(
                        f"{rate} Hz mono, {decoder.low:g}–{decoder.high:g} Hz audio, {decoder.limit} slots",
                        file=sys.stderr,
                    )
                if rate != decoder.rate:
                    raise ValueError("Input sample rate changed")
                if gap:
                    gaps += 1
                    print(
                        "Packet discontinuity. Dropping uncommitted symbols and reacquiring.",
                        file=sys.stderr,
                    )
                packets += 1
                start = time.perf_counter()
                rows = decoder.feed(pcm, gap)
                cost = time.perf_counter() - start
                cpu += cost
                peak = max(peak, cost)
                if cost > args.step:
                    print(
                        f"Update took {cost:.3f}s. Reduce --channels or increase --step.",
                        file=sys.stderr,
                    )
                display(rows, args.json, args.freq)
    except KeyboardInterrupt:
        print("Stopped", file=sys.stderr)
    finally:
        if decoder is not None:
            display(decoder.finish(), args.json, args.freq)
            seconds = decoder.samples / decoder.rate
            print(
                f"{seconds:.2f}s PCM, {packets} blocks, {gaps} gaps, {decoder.max_active} peak tracks, "
                f"{peak * 1000:.1f}ms slowest feed, {cpu / max(0.001, seconds):.3f} s work/s input",
                file=sys.stderr,
            )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument(
        "--channels", type=int, default=12, help="Maximum active tracks (default 12)"
    )
    common.add_argument(
        "--tones",
        type=float,
        nargs="+",
        help="Fixed audio tones in Hz instead of auto discovery",
    )
    common.add_argument(
        "--wpm", type=float, help="Override the approximate speed of all tracks"
    )
    common.add_argument(
        "--separation", type=float, default=100, help="Minimum peak spacing in Hz"
    )
    common.add_argument("--low", type=int, default=100, help="Low cut in audio Hz")
    common.add_argument(
        "--high", type=int, help="High cut in audio Hz (Kiwi default 4900)"
    )
    common.add_argument(
        "--duration", type=float, help="Stop after this many seconds of received audio"
    )
    common.add_argument(
        "--step", type=float, default=1.0, help="Update period in seconds"
    )
    common.add_argument(
        "--lag",
        type=float,
        default=1.5,
        help="Hold back this many seconds before emitting text",
    )
    common.add_argument(
        "--history", type=float, default=6.0, help="Bounded window length in seconds"
    )
    common.add_argument(
        "--json",
        action="store_true",
        help="Emit line-delimited JSON, one update per track",
    )
    weight_flags(common)
    modes = parser.add_subparsers(dest="mode", required=True)
    kiwi = modes.add_parser(
        "kiwi", parents=[common], help="Receive one KiwiSDR USB passband"
    )
    kiwi.add_argument("host", help="KiwiSDR hostname or IP without scheme or port")
    kiwi.add_argument("--port", type=int, default=8073)
    kiwi.add_argument(
        "--tls", action="store_true", help="Use WSS with certificate validation"
    )
    kiwi.add_argument(
        "--freq",
        required=True,
        type=float,
        help="USB dial frequency in kHz, e.g. 7020.0",
    )
    kiwi.add_argument("--name", default="pi-cw", help="Identification sent to receiver")
    kiwi.add_argument("--timeout", type=float, default=12.0)
    wav = modes.add_parser(
        "wav", parents=[common], help="Replay a PCM16 file in 512-sample packets"
    )
    wav.add_argument("path")
    wav.add_argument(
        "--realtime", action="store_true", help="Pace WAV playback at real time"
    )
    wav.add_argument(
        "--freq",
        type=float,
        help="Optionally label the recording with its USB dial in kHz",
    )
    args = parser.parse_args()
    if args.duration is not None and args.duration <= 0:
        parser.error("Duration must be positive")
    errors = (ValueError, OSError, wave.Error, EOFError)
    if args.mode == "kiwi":
        require(*RUNTIME, models=True)
        from kiwi import KiwiError, blocks

        errors += (KiwiError,)
        if args.high is None:
            args.high = 4900
        password = os.getenv("KIWI_PASSWORD", "")
        if password and not args.tls:
            parser.error("Use --tls to send KIWI_PASSWORD")
        source = blocks(
            args.host,
            args.port,
            freq_khz=args.freq,
            low=args.low,
            high=args.high,
            name=args.name,
            tls=args.tls,
            password=password,
            duration=args.duration,
            timeout=args.timeout,
        )
    else:
        require("numpy", "scipy", models=True)
        source = wave_blocks(args.path, args.duration, args.realtime)
    try:
        run(source, args)
    except errors as e:
        parser.exit(1, f"pi-cw received an error: {e}\n")


if __name__ == "__main__":
    main()
