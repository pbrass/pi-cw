"""Cache training features and per-frame targets from accepted, timed CW clips."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

if __name__ == "__main__":
    from check_deps import require

    require("numpy", "scipy", "pyarrow")

import numpy as np
from fetch import HELD, SETS
from radio import FPS, carrier, clip_pcm, features, mix


def shard(args):
    import pyarrow.parquet as pq

    root, fname = args
    data = pq.ParquetFile(root / fname)
    chunks, frames, used = [], 0, 0
    for batch in data.iter_batches(
        batch_size=128,
        columns=["verified", "recording", "guide_json", "wav_bytes", "split"],
    ):
        for r in batch.to_pylist():
            if (
                r["split"] != "train"
                or r["recording"] == HELD
                or not r["verified"]
                or not r["guide_json"]
            ):
                continue
            guide = json.loads(r["guide_json"])
            if not guide or not guide.get("edges"):
                continue
            x = clip_pcm(r["wav_bytes"])
            freq, _ = carrier(x)
            z = mix(x, freq)
            target = np.zeros(len(z), "f")
            for group in guide["edges"]:
                for a, b, _ in group:
                    target[max(0, round(FPS * a)) : round(FPS * b)] = 1.0
            if not target.any():
                continue
            frames += len(z)
            used += 1
            chunks.append(np.column_stack((features(z), target)))
    out = root / (Path(fname).stem + ".npy")
    arr = np.concatenate(chunks, axis=0)
    np.save(out, arr.astype("float16"))
    print(out.name, used, frames, flush=True)
    return {"file": fname, "clips": used, "frames": frames}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data"))
    args = parser.parse_args()
    with ProcessPoolExecutor(5) as pool:
        rows = list(pool.map(shard, [(args.data, n) for n in SETS["train"]]))
    (args.data / "acoustic.json").write_text(json.dumps(rows, indent=2))
