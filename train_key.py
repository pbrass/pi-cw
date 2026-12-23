"""Train the key state estimator on real radio and simulated complex envelopes."""

if __name__ == "__main__":
    from check_deps import require

    require("numpy", "scipy", "torch")

import numpy as np
from fetch import TRAIN
from learn import opts, train
from radio import FPS, features
from scipy.ndimage import gaussian_filter1d


def augment(seed, count=4000):
    rng = np.random.default_rng(seed)
    segs = []
    t = np.arange(FPS * 4) / FPS
    for _ in range(count):
        unit = 1.2 / np.exp(rng.uniform(np.log(6), np.log(110)))
        amp = np.zeros(len(t))
        n = rng.integers(0, 50)
        while n < len(t):
            dur = unit * FPS * (1 if rng.random() < 0.56 else 3)
            end = n + round(dur * rng.uniform(0.86, 1.14))
            amp[n:end] = 1
            n = end + round(
                rng.choice([1, 1, 1, 3, 3, 7]) * unit * FPS * rng.uniform(0.8, 1.2)
            )
        phase = 2 * np.pi * (rng.uniform(-6, 6) * t + rng.uniform(-3, 3) * (t - 2) ** 2)
        fade = rng.uniform(0, 0.37)
        env = gaussian_filter1d(amp, rng.uniform(0.45, 1.15))
        z = (
            env
            * (1 - fade + fade * np.cos(t * rng.uniform(0.5, 5)))
            * np.exp(1j * phase)
        )
        std = 10 ** rng.uniform(-2.7, -0.16)
        noise = (rng.normal(size=len(t)) + 1j * rng.normal(size=len(t))) * std
        z += gaussian_filter1d(noise, rng.uniform(0.15, 1.5))
        segs.append(np.column_stack((features(z), amp)).astype("f2"))
    return np.concatenate(segs)


if __name__ == "__main__":
    a = opts(__doc__, 3000)
    synth = augment(a.seed)
    real = np.concatenate(
        [np.load(a.data / (f + ".npy"), mmap_mode="r") for f in TRAIN]
    )
    print("Training frame pools", len(real), len(synth), flush=True)
    train("key", (real, synth), a.steps, a.seed, a.out, a.threads)
