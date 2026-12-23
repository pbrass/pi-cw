"""Shared front end. Mono PCM -> carrier -> normalized envelope features at 400 Hz."""

import io
import math
import subprocess
import wave
from pathlib import Path

import numpy as np
from scipy import fft, signal
from scipy import ndimage as ndi
from scipy.io import wavfile

RATE = 8000
FPS = 400
HOP = RATE // FPS


def clip_pcm(blob):
    with wave.open(io.BytesIO(blob)) as stream:
        assert (
            stream.getframerate(),
            stream.getnchannels(),
            stream.getsampwidth(),
        ) == (8000, 1, 2)
        return (
            np.frombuffer(stream.readframes(stream.getnframes()), "<i2").astype("f")
            / 32768
        )


def audio(path):
    """Read WAV directly. Use FFmpeg for non-WAV files."""
    path = Path(path).resolve(strict=True)
    if path.suffix.lower() == ".wav":
        sr, x = wavfile.read(path)
        if x.dtype.kind == "u":
            x = x.astype("f") - 128
        x = x.astype("f")
        if x.ndim == 2:
            x = x.mean(axis=1)
        if sr != RATE:
            g = math.gcd(sr, RATE)
            x = signal.resample_poly(x, RATE // g, sr // g)
        return x
    a = subprocess.run(
        [
            "ffmpeg",
            "-nostdin",
            "-v",
            "error",
            "-protocol_whitelist",
            "file,pipe",
            "-i",
            str(path),
            "-vn",
            "-ac",
            "1",
            "-ar",
            str(RATE),
            "-f",
            "f32le",
            "pipe:1",
        ],
        stdout=subprocess.PIPE,
        check=True,
    )
    return np.frombuffer(a.stdout, "<f4")


WIN = np.hanning(1024).astype("f")


def carrier(x):
    # Average short spectra. Sample a bounded number of frames.
    if len(x) < 1024:
        x = np.pad(x, (0, 1024 - len(x)))
    a = np.lib.stride_tricks.sliding_window_view(x, 1024)[::512]
    a = a[:: max(1, (len(a) + 1023) // 1024)]
    p = np.abs(fft.rfft(a * WIN, n=2048, axis=1))
    # RMS variation suppresses unkeyed carriers. Include mean energy for long dashes.
    s = np.std(p, axis=0) + 0.12 * np.mean(p, axis=0)
    i = np.argmax(s[31:870]) + 31
    y = np.log(s[i - 1 : i + 2].clip(1e-14))
    k = 0.5 * (y[0] - y[2]) / min(-1e-10, y[0] + y[2] - 2 * y[1])
    return (i + float(k)) * RATE / 2048, float(s[i] / max(1e-15, np.median(s[31:870])))


def mix(x, hz):
    # Hanning-windowed quadrature detector, 5 ms window, 2.5 ms step.
    w = np.hanning(HOP * 2 + 1)[1:].astype("f") / HOP
    ang = -2j * np.pi * hz / RATE
    v = (np.exp(ang * np.arange(-HOP, HOP)) * w).astype("complex64")
    y = np.pad(x, (HOP, HOP)).astype("f", copy=False)
    frames = np.lib.stride_tricks.sliding_window_view(y, 2 * HOP)[::HOP]
    z = (frames @ v.real) + 1j * (frames @ v.imag)
    return z * np.exp((ang * HOP) * np.arange(len(z))).astype("complex64")


def features(z):
    # Keep the magnitude of coherent and incoherent integrations separate.
    a = np.abs(z)
    s = np.abs(ndi.uniform_filter1d(z, 3))
    m = np.abs(ndi.uniform_filter1d(z, 7))
    b = np.abs(ndi.uniform_filter1d(z, 13))
    w = ndi.uniform_filter1d(a, 9)
    # Use overlapping blocks so that adaptation doesn't introduce steps.
    k = FPS
    if len(z) <= 2 * k:
        scale = np.quantile(m, 0.87)
    else:
        blocks = np.lib.stride_tricks.sliding_window_view(m, 2 * k)[::k]
        q = np.quantile(blocks, 0.87, axis=1)
        scale = np.interp(np.arange(len(m)), k * (np.arange(len(q)) + 1), q)
        scale = scale.clip(min=np.quantile(m, 0.90) * 0.16)[:, None]
    return (
        (np.stack((a, s, m, b, w), axis=1) / np.maximum(scale, 1e-12))
        .clip(0, 3)
        .astype("f")
    )


def infer(x, weights, prefix, dilations):
    """Pure NumPy inference for the exported time-domain convolution layers."""
    for i, d in enumerate(dilations):
        w, bias = weights[prefix + str(i) + "w"], weights[prefix + str(i) + "b"]
        pad = (len(w) // 2) * d
        v = np.pad(x, ((pad, pad), (0, 0)))
        x = v[: len(x)] @ w[0] + bias
        for j in range(1, len(w)):
            x += v[j * d : j * d + len(x)] @ w[j]
        if i + 1 < len(dilations):
            np.maximum(x, 0, out=x)
    return x


KEY_DIL = [1, 2, 3, 5, 1]
TIME_DIL = [1, 1, 2, 4, 1]
