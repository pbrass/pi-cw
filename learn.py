"""Compact temporal convolutional models. PyTorch is needed only for training."""

import time
from pathlib import Path

import numpy as np
import torch
from radio import KEY_DIL, TIME_DIL
from torch import nn


def train(kind, data, steps, seed, out, threads):
    torch.set_num_threads(threads)
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    key = kind == "key"
    widths = [5, 16, 16, 16, 12, 1] if key else [6, 32, 32, 32, 24, 5]
    dil = KEY_DIL if key else TIME_DIL
    kernels = [5, 5, 5, 5, 1] if key else [3, 5, 5, 5, 1]
    model = nn.Sequential()
    for i, (k, d) in enumerate(zip(kernels, dil)):
        model.append(
            nn.Conv1d(widths[i], widths[i + 1], k, dilation=d, padding=(k // 2) * d)
        )
        if i != len(dil) - 1:
            model.append(nn.ReLU())
    opt = torch.optim.AdamW(model.parameters(), lr=0.003, weight_decay=0.0001)
    start = time.monotonic()
    history = []
    for step in range(steps):
        if step in {int(steps * 0.7), int(steps * 0.9)}:
            for g in opt.param_groups:
                g["lr"] *= 0.35
        if key:
            rows = []
            for a, n in zip(data, [44, 20]):
                idx = rng.integers(len(a) - 256, size=n)
                rows.append(a[idx[:, None] + np.arange(256)])
            xy = torch.from_numpy(np.concatenate(rows).astype("f"))
            x, y = xy[:, :, :5], xy[:, :, 5]
            x = x * torch.rand((len(x), 1, 1)).mul(0.24).add(0.88)
        else:
            x, y = data(rng)
        logits = model(x.transpose(1, 2))
        if key:
            loss = nn.functional.binary_cross_entropy_with_logits(logits[:, 0], y)
        else:
            loss = nn.functional.cross_entropy(
                logits[:, :2], y[:, :, 0], ignore_index=-1
            )
            loss += nn.functional.cross_entropy(
                logits[:, 2:], y[:, :, 1], ignore_index=-1
            )
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        history.append(loss.item())
        if (step + 1) % 250 == 0 or step + 1 == steps or step == 19:
            print(
                kind,
                step + 1,
                "loss",
                round(float(np.mean(history)), 5),
                "elapsed",
                round(time.monotonic() - start, 1),
                flush=True,
            )
            history.clear()
            weights = {}
            for i, layer in enumerate(model[::2]):
                weights[kind + str(i) + "w"] = (
                    layer.weight.detach().numpy().transpose(2, 1, 0).copy()
                )
                weights[kind + str(i) + "b"] = layer.bias.detach().numpy()
            np.savez(Path(out) / (kind + ".npz"), **weights)
    return model


def opts(description, steps):
    import argparse

    p = argparse.ArgumentParser(description=description)
    p.add_argument("--data", type=Path, default=Path("data"))
    p.add_argument("--out", type=Path, default=Path("."))
    p.add_argument("--steps", type=int, default=steps)
    p.add_argument("--threads", type=int, default=3)
    p.add_argument("--seed", type=int, default=1037)
    args = p.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    return args
