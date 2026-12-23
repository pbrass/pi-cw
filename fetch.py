"""Download a reproducible selection of public cw-morse1 shards. No dataset code runs."""

import argparse
import hashlib
import json
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

REV = "74b21bb270716bbc78659eb51fa16f8641a1962c"
ROOT = "https://huggingface.co/datasets/parsimo2010/cw-morse1/resolve/"
TRAIN = [
    "hdsdr__00000",
    "hdsdr__00003",
    "hdsdr__00005",
    "hdsdr__00009",
    "historical__00001",
    "hdsdr-faint__00000",
    "hdsdr-swing__00000",
    "wide__00000",
]
FAST = [
    "hdsdr__00010",
    "hdsdr__00011",
    "hdsdr-extra__00000",
    "hdsdr-deep__00000",
    "hdsdr-timing__00000",
    "hdsdr-swing__00000",
]
HELD = "HDSDR_20261207_002831Z_7040kHz_RF.wav"
VALID = ["historical__00000", "hdsdr__00000", "original__00000"]
CHECKS = {
    s.split()[1]: s.split()[0]
    for s in Path(__file__).with_name("SHA256SUMS").read_text().splitlines()
    if s.strip()
}
SETS = {
    "train": ["clips/train/" + n + ".parquet" for n in TRAIN],
    "fast": ["clips/train/" + n + ".parquet" for n in FAST],
    "valid": ["clips/validation/" + n + ".parquet" for n in VALID],
    "test": [n for n in CHECKS if n.startswith("clips/test/")],
    "other": [
        n for n in CHECKS if n.startswith(("clips/guard/", "clips/original_holdout/"))
    ],
    "index": ["annotations.sqlite"],
}


PRACTICE = json.loads(Path(__file__).with_name("practice.json").read_text())
for name, details in PRACTICE.items():
    CHECKS[name] = details["sha256"]
    SETS.setdefault(details["set"], []).append(name)


def fetch(dest, name):
    file = dest / name
    file.parent.mkdir(exist_ok=True, parents=True)

    def ok(p):
        if not p.is_file():
            return False
        with p.open("rb") as f:
            return hashlib.file_digest(f, "sha256").hexdigest() == CHECKS[name]

    if ok(file):
        return
    from check_deps import require

    require(tools=("curl",))
    part = file.with_suffix(".part")
    urls = (
        [PRACTICE[name]["url"]]
        if name in PRACTICE
        else [ROOT + rev + "/" + name for rev in (REV, "main")]
    )
    for url in urls:
        done = subprocess.run(
            [
                "curl",
                "-fsSL",
                "--max-time",
                "210",
                "--retry",
                "1",
                "-o",
                str(part),
                url,
            ],
            check=False,
        )
        if done.returncode == 0 and ok(part):
            part.replace(file)
            print("Verified", name, file.stat().st_size, flush=True)
            return
    raise RuntimeError("Download or SHA256 failure for " + name)


if __name__ == "__main__":
    from check_deps import require

    require()
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("sets", nargs="+", choices=SETS)
    cli.add_argument("--data", type=Path, default=Path("data"))
    args = cli.parse_args()
    with ThreadPoolExecutor(4) as pool:
        list(
            pool.map(
                lambda x: fetch(args.data, x),
                dict.fromkeys(n for s in args.sets for n in SETS[s]),
            )
        )
