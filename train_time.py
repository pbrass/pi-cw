"""Train a second network to infer dots, dashes and boundaries from keyed events."""

import re
import sqlite3
from itertools import groupby

if __name__ == "__main__":
    from check_deps import require

    require("numpy", "scipy", "torch")

import numpy as np
import torch
from fetch import HELD
from learn import opts, train
from timing import encode


def raw(path):
    db = sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True)
    # Neither test nor validation labels enter this query. Also leave out one
    # entire training capture for a separate fast-traffic benchmark.
    cursor = db.execute(
        """
        SELECT c.id,c.text,m.symbol_index,m.kind,m.start_us,m.end_us
        FROM training c JOIN marks m ON m.clip=c.id
        WHERE c.recording!=? ORDER BY c.id,m.symbol_index,m.mark_index""",
        (HELD,),
    )
    for _, rows in groupby(cursor, key=lambda r: r[0]):
        seq = list(rows)
        text = re.sub(r"<[^>]*>", "#", seq[0][1])
        word = set()
        count = 0
        for char in text:
            if char == " ":
                word.add(count)
            else:
                count += 1
        if seq[-1][2] + 1 != count:
            continue
        events = []
        for j, (_, _, si, mark, a, b) in enumerate(seq):
            if j + 1 == len(seq):
                gap, cl = 0, -1
            else:
                gap = seq[j + 1][4] - b
                nextsi = seq[j + 1][2]
                cl = 0 if nextsi == si else 1 + int(nextsi in word)
            if (gap <= 0 and cl != -1) or b <= a:
                break
            events.append(((b - a) * 1e-6, gap * 1e-6, int(mark == "-"), cl))
        if len(events) == len(seq) and len(seq) > 1:
            yield np.asarray(events)
    db.close()


def synth(rng):
    n = int(rng.integers(7, 49))
    u = 1.2 / np.exp(rng.uniform(np.log(4.8), np.log(110)))
    dash = (rng.random(n) < rng.uniform(0.28, 0.72)).astype(int)
    cl = np.searchsorted([0.68, 0.935], rng.random(n))
    stretch = np.exp(rng.uniform(0.02, 2.35)) if rng.random() < 0.28 else 1.0
    bias = rng.uniform(-0.13, 0.13)
    v = u * np.linspace(1, rng.uniform(0.82, 1.18), n)
    sigma = rng.uniform(0.012, 0.16)
    mark = (1 + dash * rng.uniform(1.65, 2.25) + bias) * v
    gap = (np.choose(cl, [1, 3 * stretch, 7 * stretch]) - bias) * v
    change = rng.normal(0, 0.0009, n)
    mark = mark * rng.lognormal(0, sigma, n) + change
    gap = gap * rng.lognormal(0, sigma, n) - change
    gap[-1] = 0
    cl[-1] = -1
    return np.column_stack([mark, gap, dash, cl])


def make(rows, width=48):
    xs, ys = [], []
    marks = clips = 0
    for a in rows:
        clips += 1
        marks += len(a)
        features = encode(a[:, :2])
        for begin in range(0, len(a), width):
            b = a[begin : begin + width]
            x = np.zeros((width, 6), "f")
            y = np.full((width, 2), -1, "i1")
            x[: len(b)] = features[begin : begin + width]
            y[: len(b)] = b[:, 2:]
            xs.append(x)
            ys.append(y)
    print("Pool:", clips, "clips,", marks, "marks", flush=True)
    return np.stack(xs), np.stack(ys)


def batches(path, seed):
    rng = np.random.default_rng(seed)
    real = make(raw(path))
    sim = make(synth(rng) for _ in range(40000))

    def batch(rng):
        rr = rng.integers(0, len(real[0]), size=128)
        sr = rng.integers(0, len(sim[0]), size=96)
        x, y = [np.concatenate([a[rr], b[sr]]) for a, b in zip(real, sim)]
        return torch.from_numpy(x), torch.from_numpy(y.astype("int64"))

    return batch


if __name__ == "__main__":
    a = opts(__doc__, 3000)
    train(
        "time",
        batches(a.data / "annotations.sqlite", a.seed),
        a.steps,
        a.seed,
        a.out,
        a.threads,
    )
