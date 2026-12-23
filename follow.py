"""Track successive operators by changes in dominant audio frequency."""

import numpy as np
from radio import RATE, WIN
from scipy import fft
from scipy import ndimage as ndi


def turns(x):
    """Yield sample indices for successive dominant tones, never overlapping."""
    hop = 512
    if len(x) < RATE * 2:
        yield 0, len(x)
        return
    frames = np.lib.stride_tricks.sliding_window_view(x, len(WIN))[::hop]
    peaks, confidence = [], []
    for i in range(0, len(frames), 2048):
        p = np.abs(fft.rfft(frames[i : i + 2048] * WIN, axis=1)[:, 15:436]) ** 2
        p = ndi.uniform_filter1d(p, size=7, axis=0)
        peaks.append((p.argmax(1) + 15) * (RATE / 1024))
        confidence.append(p.max(1) / np.maximum(1e-18, p.sum(1)))
    pitch = ndi.median_filter(np.concatenate(peaks), 9)
    confidence = np.concatenate(confidence)
    # Require persistence rather than switching on a single weak FFT peak.
    groups = []
    for i in np.flatnonzero(confidence > 0.115):
        hz = pitch[i]
        if groups and abs(groups[-1][2] - hz) < 40 and i - groups[-1][1] < 32:
            g = groups[-1]
            g[1] = i
            g[2] = 0.88 * g[2] + 0.12 * hz
            g[3] += 1
        else:
            groups.append([i, i, hz, 1])
    stable = []
    for a, b, hz, n in groups:
        if n < 9:
            continue
        if stable and abs(hz - stable[-1][2]) < 40 and a - stable[-1][1] < 36:
            stable[-1][1] = b
        else:
            stable.append([a, b, hz])
    if len(stable) < 2:
        yield 0, len(x)
        return
    for i, (a, b, hz) in enumerate(stable):
        left = max(a - 4, (stable[i - 1][1] + a) // 2) if i else max(0, a - 4)
        right = (
            min(b + 4, (b + stable[i + 1][0]) // 2) if i + 1 < len(stable) else b + 4
        )
        yield max(0, left * hop), min(len(x), right * hop)


def follow(x, decode, wpm=None):
    results = []
    for a, b in turns(x):
        line = decode(x[a:b], wpm=wpm)
        if line["text"]:
            results.append(
                dict(start=round(a / RATE, 3), stop=round(b / RATE, 3), **line)
            )
    return results
