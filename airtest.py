"""Deterministic wideband Morse mixtures for separation and throughput tests.

Only the transmitter-side Morse timing helper is shared with the single-tone
stress tests. No model, receiver or reference decoding is used here.
"""

import string

import numpy as np

from stress import _key


def distance(reference, hypothesis):
    """Character Levenshtein distance, including spaces and punctuation."""
    if reference == hypothesis:
        return 0
    if len(hypothesis) > len(reference):
        reference, hypothesis = hypothesis, reference
    if not hypothesis:
        return len(reference)
    row = list(range(len(hypothesis) + 1))
    for i, a in enumerate(reference, 1):
        prev, row = row, [i]
        for j, b in enumerate(hypothesis, 1):
            row.append(min(prev[j] + 1, row[-1] + 1, prev[j - 1] + (a != b)))
    return row[-1]


def _words(rng):
    letters, digits = string.ascii_uppercase, string.digits

    def draw(alphabet, n):
        return "".join(alphabet[i] for i in rng.integers(len(alphabet), size=n))

    while True:
        yield draw(letters, 1) + draw(digits, 1) + draw(letters, rng.integers(2, 4))
        yield draw(digits, rng.integers(2, 5))
        for _ in range(2):
            yield draw(letters + digits, rng.integers(3, 6))


def _message(words, rng, wpm, budget, jitter):
    """Keep whole words only. Include the preceding gap in each fit decision."""
    text, spans = [], []
    for word in words:
        part = _key(word, wpm)
        if text:
            part = np.r_[7 * 1.2 / wpm, part]
        if jitter:
            part *= rng.lognormal(-(0.05**2) / 2, 0.05, len(part)).clip(0.8, 1.2)
        length = part.sum()
        if length > budget:
            break
        budget -= length
        text.append(word)
        spans.append(part)
    if not text:
        # Even a short smoke test can carry a complete abbreviation.
        for word in ("CQ", "DE", "K", "E"):
            part = _key(word, wpm)
            if part.sum() <= budget:
                return word, part
        raise ValueError("recording too short to hold one dot and the margins")
    return " ".join(text), np.concatenate(spans)


def _keying(n, rate, lead, spans):
    """Round absolute times once. Apply a raised cosine at each transition."""
    edges = np.rint((lead + np.cumsum(np.r_[0.0, spans])) * rate).astype(int)
    env = np.zeros(n, dtype=np.float32)
    env[edges[::2]] = 1
    env[edges[1::2]] = -1
    np.cumsum(env, out=env)
    # Smooth edges in 4 ms, shortening the ramp for unusually fast keying.
    half = min(
        round(rate * 0.002), np.diff(edges).min() // 2, edges[0], n - edges[-1] - 1
    )
    if half:
        offsets = np.arange(-half, half + 1)
        ramp = 0.5 + 0.5 * np.sin(np.pi * offsets / (2 * half))
        env[edges[::2, None] + offsets] = ramp
        env[edges[1::2, None] + offsets] = ramp[::-1]
    return env


def mixture(
    count=4,
    seconds=60,
    rate=12000,
    low=300,
    high=4600,
    speed=60,
    snr=12,
    seed=42,
    variant="radio",
):
    """Return (mono float32 PCM, station labels in ascending nominal Hz).

    'clean' uses ideal timing. 'radio' adds 5% mark and gap jitter, a tuning
    error up to 2 Hz, linear drift up to ±1.5 Hz, fading between 0.65 and
    1.0 gain and a shared white noise floor. SNR in dB is per nominal
    key-down carrier before fading, relative to noise in 2,500 Hz.
    'mixed' also draws each station's speed from 60–100% of the requested WPM.

    Labels contain hz, text and wpm. The first 0.2 s and last 0.75 s are
    unkeyed (scaled down for short tests). Receiver noise continues there.
    Working memory scales with audio duration, not the number of stations.
    """
    if variant not in ("clean", "radio", "mixed"):
        raise ValueError("variant must be clean, radio or mixed")
    if not isinstance(count, (int, np.integer)) or count < 1:
        raise ValueError("count must be a positive integer")
    if not np.isfinite([seconds, rate, low, high, speed, snr]).all():
        raise ValueError("all signal parameters must be finite")
    if rate < 5000 or not 0 < low <= high < rate / 2 or (count > 1 and low == high):
        raise ValueError("need rate >= 5000 and distinct positive tones below Nyquist")
    if not 0 < speed <= rate / 10 or seconds <= 0:
        raise ValueError("need positive duration and at least 12 samples per dot")
    n = round(seconds * rate)
    centers = np.linspace(low, high, count) if count > 1 else [(low + high) / 2]
    if np.any(np.diff(centers) <= 0):
        raise ValueError("carrier spacing too fine for distinct frequencies")
    noisy = variant != "clean"
    if noisy:
        # One receiver noise floor, independent of the number of carriers.
        sigma = np.sqrt(0.5 * rate / 5000) * 10 ** (-snr / 20)
        pcm = np.random.default_rng([seed, 0]).standard_normal(n, dtype=np.float32)
        pcm *= sigma
    else:
        pcm = np.zeros(n, dtype=np.float32)
    t = np.arange(n, dtype=np.float64) / rate
    spacing = (high - low) / (count - 1) if count > 1 else rate
    excursion = min(1.0, spacing / 10, low / 4, (rate / 2 - high) / 4)
    labels = []
    for i, hz in enumerate(centers, 1):
        rng = np.random.default_rng([seed, i])
        words = _words(np.random.default_rng([seed, i, 1]))
        lead = min(0.2, 0.10 * seconds) + rng.uniform(0, min(0.25, 0.05 * seconds))
        tail = min(0.75, 0.15 * seconds)
        wpm = speed * rng.uniform(0.6, 1.0) if variant == "mixed" else speed
        text, spans = _message(words, rng, wpm, seconds - lead - tail, noisy)
        labels.append({"hz": float(hz), "text": text, "wpm": float(wpm)})
        env = _keying(n, rate, lead, spans)
        offset = swing = 0.0
        if noisy:
            offset = excursion * rng.uniform(-2, 2)
            swing = excursion * rng.uniform(-1.5, 1.5)
            env *= 0.825 + 0.175 * np.cos(
                2 * np.pi * rng.uniform(0.15, 0.65) * t + rng.uniform(0, 2 * np.pi)
            )
        # Integrate the linear drift to get a continuous phase, even in gaps.
        phase = (hz + offset - swing + (swing / seconds) * t) * (2 * np.pi * t)
        phase += rng.uniform(0, 2 * np.pi)
        np.sin(phase, out=phase)
        env *= phase
        pcm += env
    pcm *= 0.95 / np.max(np.abs(pcm))
    return pcm, labels
