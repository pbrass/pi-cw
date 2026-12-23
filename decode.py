# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy>=2.1,<3", "scipy>=1.14,<2"]
# ///
"""Transcribe one dominant International Morse (CW) audio signal."""

import argparse
import json
import string
from functools import lru_cache
from pathlib import Path

if __name__ == "__main__":
    from check_deps import require

    require("numpy", "scipy", models=True)

import numpy as np
from radio import FPS, KEY_DIL, TIME_DIL, audio, carrier, features, infer, mix
from scipy import fft, signal
from scipy import ndimage as ndi
from timing import encode

MORSE = dict(
    zip(
        string.ascii_uppercase + string.digits,
        (
            ".- -... -.-. -.. . ..-. --. .... .. .--- -.- .-.. -- -. --- .--. "
            "--.- .-. ... - ..- ...- .-- -..- -.-- --.. ----- .---- ..--- ...-- "
            "....- ..... -.... --... ---.. ----."
        ).split(),
        strict=True,
    )
)
MORSE.update(
    {
        ".": ".-.-.-",
        ",": "--..--",
        "?": "..--..",
        "'": ".----.",
        "!": "-.-.--",
        "/": "-..-.",
        "(": "-.--.",
        ")": "-.--.-",
        "&": ".-...",
        ":": "---...",
        ";": "-.-.-.",
        "=": "-...-",
        "+": ".-.-.",
        "-": "-....-",
        "_": "..--.-",
        '"': ".-..-.",
        "$": "...-..-",
        "@": ".--.-.",
        "<SK>": "...-.-",
        "<SN>": "...-.",
        "<HH>": "........",
        "<SOS>": "...---...",
    }
)
TEXT = {bits: k for k, bits in MORSE.items()}


@lru_cache(maxsize=1)
def models():
    weights = {}
    for k in ("key", "time"):
        with np.load(Path(__file__).with_name(k + ".npz"), allow_pickle=False) as f:
            weights.update({s: np.ascontiguousarray(f[s]) for s in f.files})
    return weights


def events(logit, wpm=None):
    state = logit > 0
    # Short threshold excursions in a long dot or gap are usually noise.
    for iteration in range(3):
        cross = np.flatnonzero(np.diff(np.r_[False, state, False]))
        if not len(cross):
            return np.empty((0, 2))
        lens = np.diff(cross)
        estimate = (1.2 * FPS / wpm) if wpm else np.quantile(lens, 0.28)
        cutoff = [2.7, 0.36 * estimate, 0.44 * estimate][iteration]
        bad = np.flatnonzero(lens < min(42, max(2.7, cutoff)))
        if not bad.size:
            if iteration < 2:
                continue
            break
        # Close undersized gaps before discarding undersized marks on the next pass.
        for i in bad:
            state[cross[i] : cross[i + 1]] = bool(i % 2)
    pairs = np.flatnonzero(np.diff(np.r_[False, state, False])).reshape(-1, 2)
    # Refine edges inside the hop by linear interpolation at the crossing.
    ext = np.pad(logit, (1, 1), constant_values=-8)
    a, b = ext[pairs], ext[pairs + 1]
    return (pairs - 1 + a / (a - b)) / FPS


def classify(pairs, weights, wpm=None, *, timed=False):
    mark = pairs[:, 1] - pairs[:, 0]
    gap = np.r_[pairs[1:, 0] - pairs[:-1, 1], 0]
    x = encode(np.column_stack((mark, gap)), 1.2 / wpm if wpm else None)
    # A right-padded minimum length matches training for short clips.
    pred = infer(
        np.pad(x, ((0, max(0, 48 - len(x))), (0, 0))), weights, "time", TIME_DIL
    )[: len(x)]
    bit = pred[:, :2].argmax(1)
    end = pred[:, 2:].argmax(1)
    end[-1] = 1
    # Very regular Farnsworth sending can have enormous inter-letter gaps.
    # Identify its tight short-gap cluster independently of absolute speed.
    rel = gap[gap > 0]
    if len(rel) > 15:
        base = np.quantile(np.r_[mark, rel], 0.22)
        wide = rel[rel > base * 2.1]
        if len(wide) >= 5:
            center = np.quantile(wide, 0.33)
            if center > 4.15 * base and np.mean(abs(wide / center - 1) < 0.10) > 0.55:
                end[gap > center * 0.77] = 1
                end[gap > center * 1.58] = 2
    # Mark + following intra-character gap mitigates unequal key weighting.
    spans = (mark + gap) / (2 + 2 * bit)
    values = spans[(end == 0) & (gap > 0)]
    dot_ms = float(
        1000 * np.median(values if len(values) > 2 else mark / (1 + 2 * bit))
    )
    if timed:
        return bit, end, 1200 / dot_ms
    code = []
    parts = []
    for i in range(len(mark)):
        parts.append("-" if bit[i] else ".")
        if end[i]:
            code.append("".join(parts))
            parts = []
            if end[i] == 2:
                code.append("/")
    text = "".join((" " if c == "/" else TEXT.get(c, "�")) for c in code)
    return {"text": text, "morse": " ".join(code), "wpm": round(1200 / dot_ms, 1)}


def phase_candidate(z, unit):
    # If the oscillator is phase-coherent across the entire clip, project
    # onto its measured phase and integrate over a fraction of a dot.
    n = fft.next_fast_len(4 * len(z))
    spec = fft.fft(z, n)
    side = max(1, round(n * 14 / FPS))
    k = np.argmax(abs(np.r_[spec[-side:], spec[:side]])) - side
    y = z * np.exp((-2j * np.pi * k / n) * np.arange(len(z)))
    y *= np.exp(-1j * np.angle(y.mean()))
    if y.real.mean() < 0.65 * y.imag.std():
        return None
    blocks = np.asarray([s.mean() for s in np.array_split(y, 8)])
    if np.count_nonzero(abs(np.angle(blocks)) < 0.44) < 7:
        return None
    width = max(2, round(0.68 * unit * FPS))
    avg = ndi.uniform_filter1d(y.real, width)
    low, high = np.quantile(avg, [0.22, 0.80])
    return events(avg - (low + 0.48 * (high - low)), 1.2 / unit)


def regularity(pairs, unit):
    if len(pairs) < 3:
        return 1.0
    m = (pairs[:, 1] - pairs[:, 0]) / unit
    g = (pairs[1:, 0] - pairs[:-1, 1]) / unit
    em = np.minimum(abs(m - 1), abs(m / 3 - 1))
    eg = np.minimum.reduce([abs(g - 1), abs(g / 3 - 1), abs(g / 7 - 1)])
    return np.mean(np.minimum(1, np.r_[em, eg]))


def decode(x, hz=None, wpm=None):
    """x must be a one-dimensional 8000 Hz mono array. No metadata is used."""
    x = np.asarray(x, dtype="f")
    if x.ndim != 1 or not np.isfinite(x).all():
        raise ValueError("Expected finite mono samples")
    if hz is not None and not 50 <= hz <= 3800:
        raise ValueError("Use an audio tone between 50 and 3800 Hz")
    if wpm is not None and not 3 <= wpm <= 120:
        raise ValueError("WPM must be between 3 and 120")
    empty = {"text": "", "morse": "", "wpm": None, "hz": None, "marks": 0}
    if len(x) < 80 or not np.any(x):
        return empty
    x = x / max(1.0e-12, np.max(np.abs(x)))
    if hz is None:
        hz, contrast = carrier(x)
        if contrast < 2.5:
            return empty
    z = mix(x, hz)
    weights = models()
    logits = infer(features(z), weights, "key", KEY_DIL)[:, 0]
    pairs = events(logits, wpm)
    if not len(pairs):
        return empty
    result = classify(pairs, weights, wpm)
    speed = wpm or result["wpm"]
    if speed > 33 and len(pairs) >= 4 and speed < 140:
        # Revisit quick sending at a longer timescale. The complex
        # signal has already been translated to a near-zero frequency.
        fac = min(20, round(10 * speed / 31))
        slow = signal.resample_poly(z, fac, 10)
        scores = infer(features(slow), weights, "key", KEY_DIL)[:, 0]
        second = events(scores - 0.28, speed * 10 / fac) * 10 / fac
        if (
            len(second) > 2
            and regularity(second, 1.2 / speed) < regularity(pairs, 1.2 / speed) * 1.22
        ):
            pairs = second
            result = classify(pairs, weights, wpm)
    if (
        14 < len(pairs)
        and 5 < speed < 120
        and len(z) < FPS * 80
        and regularity(pairs, 1.2 / speed) > 0.085
    ):
        ph = phase_candidate(z, 1.2 / speed)
        if (
            ph is not None
            and regularity(ph, 1.2 / speed) < regularity(pairs, 1.2 / speed) * 0.97
        ):
            pairs = ph
            result = classify(pairs, weights, wpm)
    return dict(**result, hz=round(hz, 1), marks=len(pairs))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("audio", nargs="+", type=Path)
    p.add_argument(
        "--hz", type=float, help="Audio tone in Hz, e.g. 700. Default is automatic."
    )
    p.add_argument(
        "--wpm", type=float, help="Character speed hint for short or ambiguous clips"
    )
    p.add_argument(
        "--json",
        action="store_true",
        help="Emit one JSON record per file, with dots and dashes",
    )
    p.add_argument(
        "--follow",
        action="store_true",
        help="Retune between successive operators and output timestamped turns",
    )
    args = p.parse_args()
    if args.follow and args.hz is not None:
        p.error("--follow retunes automatically, omit --hz")
    if any(path.suffix.lower() != ".wav" for path in args.audio):
        from check_deps import require

        require(tools=("ffmpeg",))
    for path in args.audio:
        if not path.is_file():
            p.error(f"Audio file not found: {path}")
        if args.follow:
            from follow import follow

            turns = follow(audio(path), decode, args.wpm)
            if args.json:
                print(
                    json.dumps({"file": str(path), "turns": turns}, ensure_ascii=False)
                )
            else:
                if len(args.audio) > 1:
                    print(path)
                for turn in turns:
                    print(
                        f"{turn['start']:8.2f}s  {turn['hz']:6.1f} Hz  {turn['wpm']:5.1f} WPM  {turn['text']}"
                    )
            continue
        result = decode(audio(path), args.hz, args.wpm)
        if args.json:
            print(json.dumps(dict(file=str(path), **result), ensure_ascii=False))
        elif len(args.audio) == 1:
            print(result["text"])
        else:
            print(str(path) + "\t" + result["text"])


if __name__ == "__main__":
    main()
