"""Independent paired Morse test signals. No training data or decoder imports.

Each trial uses the same message and center frequency in four conditions.
The SNR convention is nominal key-down carrier power divided by noise
power in 2,500 Hz, before any fades. White noise spans 0–4,000 Hz.
"""

import string

import numpy as np

RATE = 8000
LETTERS = string.ascii_uppercase
SYMBOLS = dict(
    zip(
        LETTERS + string.digits + "/?,.=",
        (
            ".- -... -.-. -.. . ..-. --. .... .. .--- -.- .-.. -- -. --- .--. "
            "--.- .-. ... - ..- ...- .-- -..- -.-- --.. "
            "----- .---- ..--- ...-- ....- ..... -.... --... ---.. ----. "
            "-..-. ..--.. --..-- .-.-.- -...-"
        ).split(),
        strict=True,
    )
)


def _message(rng):
    def draw(chars, n):
        return "".join(rng.choice(list(chars), n))

    call = draw(LETTERS, 1) + draw(string.digits, 1) + draw(LETTERS, 3)
    groups = [
        draw(LETTERS + string.digits, rng.integers(3, 6))
        for _ in range(rng.integers(2, 4))
    ]
    i = rng.integers(len(groups))
    groups[i] += draw("/?,.=", 1)
    return " ".join([call, *groups])


def _key(text, wpm, effective=None, hand=None):
    """Build alternating key-down and key-up times, starting and ending down."""
    unit = 1.2 / wpm
    # PARIS has 31 fixed units plus 19 units of adjustable spacing.
    space = unit if effective is None else (60 / effective - 31 * unit) / 19
    spans = []
    for i, word in enumerate(text.split()):
        if i:
            spans.append(7 * space)
        for j, char in enumerate(word):
            if j:
                spans.append(3 * space)
            for k, mark in enumerate(SYMBOLS[char]):
                if k:
                    spans.append(unit)
                spans.append(unit if mark == "." else 3 * unit)
    spans = np.asarray(spans)
    if hand is not None:
        # Per-operator weighting, gradual tempo change and independent jitter.
        bias = hand.uniform(-0.1, 0.1)
        spans[::2] *= 1 + bias
        spans[1::2] *= 1 - bias
        spans *= 1 + hand.uniform(-0.1, 0.1) * np.linspace(-1, 1, len(spans))
        spans *= hand.lognormal(0, 0.11, len(spans))
    return spans


def _tone(spans, hz, hand=None):
    edges = np.rint(RATE * (0.16 + np.cumsum(np.r_[0.0, spans]))).astype(int)
    key = np.zeros(edges[-1] + RATE // 5)
    key[edges] = np.tile([1.0, -1.0], len(edges) // 2)
    taper = np.hanning(33)
    env = np.convolve(key.cumsum(), taper / taper.sum(), mode="same")
    t = np.arange(len(env)) / RATE
    phase = hz * t
    if hand is not None:
        # Linear carrier drift of ±2–10 Hz around the tuned center.
        swing = hand.choice([-1, 1]) * hand.uniform(2, 10)
        phase += swing * t * (t / t[-1] - 1)
        env *= 0.68 + 0.32 * np.cos(
            2 * np.pi * hand.uniform(0.1, 0.6) * t + hand.uniform(0, 2 * np.pi)
        )
    return env * np.sin(2 * np.pi * phase)


def _noise(tone, db, rng):
    # Unit-amplitude sine power is 1/2. Set the noise variance at full bandwidth.
    sigma = np.sqrt(0.5 * (RATE / 2 / 2500) * 10 ** (-db / 10))
    return tone + rng.normal(0, sigma, len(tone))


def cases(n=100, seed=13057):
    """Yield n cases per condition as (condition, text, 8 kHz float32 mono)."""
    for trial in range(n):
        rng = np.random.default_rng([seed, trial])
        speed = rng.integers(6, 46)
        hz = rng.uniform(310, 1490)
        char_rate, overall = rng.integers(15, 29), rng.integers(6, 15)
        while True:
            text = _message(rng)
            regular = _key(text, speed)
            spaced = _key(text, char_rate, overall)
            hand = _key(text, speed, hand=rng)
            if max(regular.sum(), spaced.sum(), hand.sum()) < 59.5:
                break
        clean = _tone(regular, hz)
        signals = (
            ("clean", clean),
            ("farnsworth", _tone(spaced, hz)),
            ("noisy", _noise(clean, -8, rng)),
            ("irregular", _noise(_tone(hand, hz, rng), 6, rng)),
        )
        for condition, audio in signals:
            yield condition, text, (0.95 * audio / np.max(np.abs(audio))).astype("f4")


def fast_cases(n=50, seed=8055):
    """Yield n paired trials at each of 50, 60, 80 and 100 WPM.

    Each trial holds message, pitch and relative timing perturbations fixed
    across speeds. Radio clips use independent lognormal jitter per mark and
    gap (about 5% standard deviation), a smooth 0.65–1 gain envelope and
    white noise at +6 dB in 2,500 Hz before fading. Clean clips use ideal timing.
    """
    for trial in range(n):
        rng = np.random.default_rng([seed, trial])
        text, hz = _message(rng), rng.uniform(310, 1490)
        seconds_at_one_wpm = _key(text, 1)
        jitter = rng.lognormal(-(0.05**2) / 2, 0.05, len(seconds_at_one_wpm))
        fade_hz, phase = rng.uniform(0.25, 0.65), rng.uniform(0, 2 * np.pi)
        for speed in (50, 60, 80, 100):
            spans = seconds_at_one_wpm / speed
            clean = _tone(spans, hz)
            radio = _tone(spans * jitter, hz)
            t = np.arange(len(radio)) / RATE
            radio *= 0.825 + 0.175 * np.cos(2 * np.pi * fade_hz * t + phase)
            for label, audio in (("clean", clean), ("radio", _noise(radio, 6, rng))):
                yield (
                    f"fast_{speed}_{label}",
                    text,
                    (0.95 * audio / np.max(np.abs(audio))).astype("f4"),
                )
