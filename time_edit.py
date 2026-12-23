"""Compare three direct timing-weight edits on cw-morse1 clips.

For each of dash, intra-character gap, and word gap, sweep a single final
weight from -0.20 to +0.20 relative to its original value in steps of 0.01.
On frozen development activations choose the largest reduction in character
edits that doesn't hurt any of the three groups, breaking ties by input index.
Reduce the intra-character adjustment from +0.20 to +0.18 after replay to
avoid two spurious high-speed decodes near the 135 WPM cutoff. The CLI
measures the joint change from audio, including speed estimation and
rejection. The valid split is the selection data. The fast, other and test
splits check generalization. Each clip goes through carrier estimation and
the streaming symbol decoder once, without track selection or packet framing.
"""


def edit_timing(weights):
    """Return a shallow copy with a private, edited time4w tensor."""
    w = weights["time4w"].copy()
    w[0, 7, 1] += 0.02  # dash
    w[0, 10, 2] += 0.18  # intra-character gap
    w[0, 9, 4] -= 0.05  # word gap
    return {**weights, "time4w": w}


def main():
    import argparse
    from pathlib import Path

    from check_deps import require

    require("numpy", "scipy", "pyarrow", "rapidfuzz", models=True)
    import pyarrow.parquet as pq
    from rapidfuzz.distance.Levenshtein import distance

    from benchmark import normalize, radio_rows
    from decode import models
    from fetch import HELD, SETS
    from key_edit import edit_fast
    from radio import carrier, clip_pcm
    from stream import Track, split_band, symbols

    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--data", type=Path, default=Path("data"))
    cli.add_argument(
        "--sets",
        nargs="+",
        choices=["valid", "fast", "test", "other"],
        default=["valid"],
    )
    args = cli.parse_args()

    def validation():
        columns = ["recording", "text", "wav_bytes", "verified"]
        for name in SETS["valid"]:
            for batch in pq.ParquetFile(args.data / name).iter_batches(
                64, columns=columns
            ):
                for row in batch.to_pylist():
                    source = row["recording"]
                    if source == HELD or not row["verified"] or not row["text"]:
                        continue
                    group = "WebSDR"
                    if source.startswith("HDSDR_"):
                        group = "HDSDR 20m" if "_140" in source else "HDSDR 40m"
                    yield group, None, row["text"], clip_pcm(row["wav_bytes"])

    base = models()
    edited = edit_timing(base)
    fast = edit_fast(base)
    configs = ((base, base), (base, fast), (edited, base), (edited, fast))
    print(
        "Group      clips   chars  original CER      fast only       timing only     combined",
        flush=True,
    )
    for split in args.sets:
        counts = {}
        rows = validation() if split == "valid" else radio_rows(args.data, split)
        for group, _, truth, x in rows:
            stats = counts.setdefault(group, [0] * 6)
            ref = normalize(truth)
            stats[0] += 1
            stats[1] += len(ref)
            hz, _ = carrier(x)
            z = split_band(x, 8000, [hz])[0]
            for i, (weights, high_speed) in enumerate(configs, 2):
                items, _ = symbols(
                    Track(1, hz, 0, 0),
                    z,
                    len(x) / 8000,
                    weights,
                    fast_weights=high_speed,
                )
                text = "".join(c + (" " if gap else "") for _, _, c, gap in items)
                stats[i] += distance(ref, text.strip())
        if len(counts) > 1:
            counts[split] = list(map(sum, zip(*counts.values())))
        for group, (n, chars, *errors) in counts.items():
            print(
                f"{group:10} {n:6} {chars:6} ",
                "  ".join(f"{e:5} {e / chars:7.3%}" for e in errors),
                flush=True,
            )


if __name__ == "__main__":
    main()
