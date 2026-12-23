"""End-to-end error rates from raw audio only. No reference tone or speed hints."""

import argparse
import json
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

if __name__ == "__main__":
    from check_deps import require

    require("numpy", "scipy", "rapidfuzz", models=True)

from decode import decode
from fetch import HELD, SETS
from radio import audio, clip_pcm
from rapidfuzz.distance.Levenshtein import distance


def normalize(t):
    t = (
        t.upper()
        .replace("<BT>", "=")
        .replace("<AR>", "+")
        .replace("<AS>", "&")
        .replace("<KN>", "(")
    )
    return " ".join(t.split())


def radio_rows(root, split):
    import pyarrow.parquet as pq

    for name in SETS[split]:
        f = pq.ParquetFile(root / name)
        for batch in f.iter_batches(
            batch_size=128,
            columns=[
                "clip_id",
                "recording",
                "text",
                "character_wpm",
                "wav_bytes",
                "verified",
            ],
        ):
            for r in batch.to_pylist():
                if not r["verified"] or not r["text"]:
                    continue
                if split == "fast" and (
                    r["recording"] != HELD or (r["character_wpm"] or 0) < 60
                ):
                    continue
                yield split, r["clip_id"], r["text"], clip_pcm(r["wav_bytes"])


def samples(root, split):
    if split in ("synthetic", "qrq"):
        from stress import cases, fast_cases

        for i, (cond, text, x) in enumerate(
            cases(n=150, seed=731442)
            if split == "synthetic"
            else fast_cases(n=100, seed=731443)
        ):
            yield cond, str(i), text, x
    elif split == "arrl":
        # W1AW stores procedural signs and an unkeyed trailing control in
        # these text sources. Encode audible signs with their Morse equivalents.
        for path in sorted(root.glob("26030*WPM.mp3")):
            txt = path.name.replace("WPM.mp3", ".txt").replace("_075.", "_07_5.")
            ref = (root / txt).read_bytes().decode("latin-1").replace("\x1a", "")
            ref = (
                ref.replace("\x89", "=")
                .replace("\x83", "&")
                .replace("<\r", "\r")
                .replace("\x82", "+")
            )
            yield split, path.name, ref, audio(path)
    elif split == "speedcheck":
        for path in sorted(root.glob("paris_*_s.wav")):
            yield split, path.name, "PARIS", audio(path)
        for path in sorted(root.glob("Motto_*BpM.mp3")):
            yield (
                split,
                path.name,
                "DIE MORSETELEGRAFIE IST DER URKNALL DES INTERNETS.",
                audio(path),
            )
    else:
        yield from radio_rows(root, split)


def measure(row):
    cond, name, ref, x = row
    guess = decode(x)
    pred, truth = normalize(guess["text"]), normalize(ref)
    return {
        "condition": cond,
        "id": name,
        "errors": distance(truth, pred),
        "chars": len(truth),
        "seconds": round(len(x) / 8000, 6),
        "hz": guess["hz"],
        "wpm": guess["wpm"],
        "truth": truth,
        "pred": pred,
    }


def run(args):
    report = {}
    with ProcessPoolExecutor(args.workers) as pool:
        for s in args.sets:
            buckets = defaultdict(list)
            for r in pool.map(measure, samples(args.data, s), chunksize=8):
                buckets[r["condition"]].append(r)
            expected = {
                "arrl": 11,
                "speedcheck": 8,
                "fast": 313,
                "test": 5556,
                "valid": 4626,
                "qrq": 800,
                "synthetic": 600,
                "other": 172,
            }
            found = sum(map(len, buckets.values()))
            if found != expected[s]:
                raise ValueError(
                    f"Expected {expected[s]} examples for {s}, got {found}"
                )
            for cond, rows in buckets.items():
                err = sum(r["errors"] for r in rows)
                n = sum(r["chars"] for r in rows)
                exact = sum(r["errors"] == 0 for r in rows)
                report[cond] = {
                    "clips": len(rows),
                    "exact": exact,
                    "edits": err,
                    "characters": n,
                    "cer": round(err / n, 7),
                    "seconds": round(sum(r["seconds"] for r in rows), 2),
                }
                print(cond, report[cond], flush=True)
                if args.details:
                    args.details.mkdir(exist_ok=True, parents=True)
                    (args.details / (cond + ".json")).write_text(
                        json.dumps(rows, ensure_ascii=False)
                    )
    if args.out:
        args.out.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument(
        "sets",
        nargs="+",
        choices=[
            "valid",
            "test",
            "fast",
            "other",
            "arrl",
            "speedcheck",
            "synthetic",
            "qrq",
        ],
    )
    cli.add_argument("--data", type=Path, default=Path("data"))
    cli.add_argument("--workers", type=int, default=4)
    cli.add_argument(
        "--details",
        type=Path,
        help="Save reference and predicted text locally for inspection",
    )
    cli.add_argument("--out", type=Path)
    args = cli.parse_args()
    if set(args.sets).intersection({"valid", "test", "fast", "other"}):
        require("pyarrow")
    if set(args.sets).intersection({"arrl", "speedcheck"}):
        require(tools=("ffmpeg",))
    run(args)
