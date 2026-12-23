"""Measure simultaneous CW decoding from one unlabelled 12 kHz audio stream.

Example: python capacity.py --counts 1 4 8 16 --speeds 40 60 --seeds 42 43

Wall and process CPU ratios include feeding and flushing, excluding synthesis,
model loading and scoring. Each update gets one step of wall time. Overruns
reduce the time available for the next update. The final flush has no deadline. Peak RSS
is the process high-water mark, including generation and earlier cases.
"""

import argparse
import json
import os
import platform
import resource
import sys
import time
from collections import defaultdict
from itertools import product
from pathlib import Path
from statistics import median

if __name__ == "__main__":
    # Set before importing the numerical libraries, even if inherited from a shell.
    for var in (
        "OPENBLAS_NUM_THREADS",
        "OMP_NUM_THREADS",
        "MKL_NUM_THREADS",
        "BLIS_NUM_THREADS",
        "VECLIB_MAXIMUM_THREADS",
    ):
        os.environ[var] = "1"

    from check_deps import require

    require("numpy", "scipy", models=True)

import numpy as np
import scipy
from scipy.optimize import linear_sum_assignment

from airtest import distance, mixture
from key_edit import weight_flags
from stream import StreamDecoder

RATE = 12000
BLOCK = 512
TOLERANCE = 25.0
MAX_CER = 0.05


def score(labels, rows):
    """Associate by frequency alone, then score append-only text verbatim."""
    tracks = defaultdict(list)
    for row in rows:
        tracks[row["track"]].append(row)
    heard = [
        {
            "track": int(uid),
            "hz": float(median(r["hz"] for r in parts)),
            "text": "".join(r["text"] for r in parts),
        }
        for uid, parts in sorted(tracks.items())
    ]
    hz = np.array([r["hz"] for r in labels])
    offset = abs(hz[:, None] - np.array([r["hz"] for r in heard]))
    # One forbidden assignment costs more than every legal pairing together.
    # Maximize the number of valid pairs, then minimize total frequency error.
    forbidden = (len(labels) + 1) * TOLERANCE
    ii, jj = linear_sum_assignment(np.where(offset <= TOLERANCE, offset, forbidden))
    matches = {i: j for i, j in zip(ii, jj) if offset[i, j] <= TOLERANCE}
    unmatched = set(range(len(heard))) - set(matches.values())
    extra = sum(len(heard[j]["text"]) for j in unmatched)
    stations = []
    for i, expected in enumerate(labels):
        stream = heard[matches[i]] if i in matches else {}
        ref = expected["text"]
        edits = distance(ref, stream.get("text", ""))
        stations.append(
            {
                "hz": expected["hz"],
                "wpm": expected.get("wpm"),
                "track": stream.get("track"),
                "observed_hz": stream.get("hz"),
                "chars": len(ref),
                "edits": edits,
                "cer": edits / len(ref),
            }
        )
    errors = extra + sum(s["edits"] for s in stations)
    chars = sum(s["chars"] for s in stations)
    return {
        "valid": sum(s["cer"] <= MAX_CER for s in stations),
        "missing": len(labels) - len(matches),
        "spurious": len(unmatched),
        "extra_chars": extra,
        "edits": errors,
        "chars": chars,
        "cer": errors / chars,
        "worst_cer": max(s["cer"] for s in stations),
        "stations": stations,
    }


def measure(pcm, decoder, step):
    """Replay without sleeping. Group packet work into decoder-step deadlines."""
    rows, times = [], []
    stride = round(step * RATE)
    budget = stride / RATE
    overdue = worst = 0.0
    missed = 0
    cpu_start = time.process_time()
    begin = time.perf_counter()
    for lo in range(0, len(pcm), stride):
        stop = min(lo + stride, len(pcm))
        before = time.perf_counter()
        for j in range(lo, stop, BLOCK):
            rows.extend(decoder.feed(pcm[j : min(j + BLOCK, stop)]))
        if stop - lo == stride:
            elapsed = time.perf_counter() - before
            times.append(elapsed)
            overdue = max(0.0, overdue + elapsed - budget)
            missed += overdue > 0
            worst = max(worst, overdue)
    flush = time.perf_counter()
    rows.extend(decoder.finish())
    end = time.perf_counter()
    cpu = time.process_time() - cpu_start
    duration = len(pcm) / RATE
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return rows, {
        "wall_s": end - begin,
        "cpu_s": cpu,
        "wall_rtf": (end - begin) / duration,
        "cpu_rtf": cpu / duration,
        "rss_mib": rss / (2**20 if sys.platform == "darwin" else 1024),
        "max_active": decoder.max_active,
        "updates": len(times),
        "missed_deadlines": missed,
        "max_late_ms": 1000 * worst,
        "flush_ms": 1000 * (end - flush),
        "p95_ms": float(np.percentile(times, 95)) * 1000 if times else None,
    }


def run(count, speed, seed, args):
    pcm, labels = mixture(
        count=count,
        speed=speed,
        seed=seed,
        seconds=args.seconds,
        rate=RATE,
        variant=args.variant,
        snr=args.snr,
    )
    # This ceiling and scan range are fixed across the sweep, independent of labels.
    decoder = StreamDecoder(
        RATE,
        channels=args.channels,
        separation=args.separation,
        low=100,
        high=4900,
        step=args.step,
        lag=args.lag,
        history=args.history,
        baseline=args.baseline,
        force_edit=args.force_edit,
    )
    rows, timing = measure(pcm, decoder, args.step)
    return dict(count=count, speed=speed, seed=seed, **timing, **score(labels, rows))


def _summary(r):
    p95 = "-" if r["p95_ms"] is None else f"{r['p95_ms']:.1f}"
    deadlines = f"{r['missed_deadlines']}/{r['updates']}"
    return (
        f"{r['count']:3} {r['speed']:4g} {r['seed']:6} {r['valid']:3} "
        f"{r['missing']:4} {r['spurious']:4} {r['max_active']:4} "
        f"{r['cer']:7.2%} {r['worst_cer']:7.2%} "
        f"{r['wall_rtf']:6.3f} {r['cpu_rtf']:6.3f} {p95:>7} "
        f"{deadlines:>8} {r['rss_mib']:6.1f}"
    )


def passed(r):
    return (
        r["valid"] == r["count"]
        and not r["missing"]
        and not r["spurious"]
        and r["updates"] > 0
        and not r["missed_deadlines"]
    )


def system_info():
    device = Path("/proc/device-tree/model")
    return dict(
        machine=platform.machine(),
        system=platform.system(),
        board=device.read_text(errors="replace").rstrip("\x00")
        if device.is_file()
        else None,
        python=platform.python_version(),
        numpy=np.__version__,
        scipy=scipy.__version__,
    )


def main(argv=None):
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    sweeps = (
        ("counts", int, "1,4,8,16"),
        ("speeds", float, "60"),
        ("seeds", int, "42"),
    )
    for name, _, default in sweeps:
        parser.add_argument(
            "--" + name,
            nargs="+",
            default=[default],
            help=f"Space or comma separated (default {default})",
        )
    parser.add_argument("--seconds", type=float, default=60)
    parser.add_argument(
        "--variant", choices=("clean", "radio", "mixed"), default="radio"
    )
    parser.add_argument(
        "--channels", type=int, default=48, help="Fixed discovery ceiling"
    )
    parser.add_argument(
        "--separation", type=float, default=100, help="Minimum detected spacing in Hz"
    )
    parser.add_argument(
        "--snr", type=float, default=12, help="Per-carrier dB in 2500 Hz"
    )
    parser.add_argument("--step", type=float, default=1.0)
    parser.add_argument("--lag", type=float, default=1.5)
    parser.add_argument("--history", type=float, default=6)
    parser.add_argument(
        "--json", type=Path, help="Write configuration, results and per-station errors"
    )
    weight_flags(parser)
    args = parser.parse_args(argv)
    try:
        for name, convert, _ in sweeps:
            values = [
                convert(x) for word in getattr(args, name) for x in word.split(",")
            ]
            setattr(args, name, values)
        if min(args.seeds) < 0:
            parser.error("Seeds must be nonnegative")
        config = dict(vars(args), rate=RATE, match_hz=TOLERANCE, max_cer=MAX_CER)
        del config["json"]
        print(
            f"{args.variant} | {args.seconds:g}s | {args.channels} slots | "
            "OK = CER <= 5% | CPU and wall in seconds per audio second"
        )
        print(
            "  N  WPM   SEED  OK LOST SPUR PEAK     CER   WORST   WALL    CPU   p95ms   MISSED    MiB"
        )
        results = []
        passes = defaultdict(dict)
        for count, speed, seed in product(args.counts, args.speeds, args.seeds):
            result = run(count, speed, seed, args)
            result["passed"] = passed(result)
            passes[speed][count] = passes[speed].get(count, True) and result["passed"]
            print(_summary(result), flush=True)
            if args.json:
                results.append(result)
        for speed, values in passes.items():
            counts = [n for n, ok in values.items() if ok]
            print(
                f"{speed:g} WPM | largest passing count across all seeds: {max(counts, default='none')}"
            )
        if args.json:
            args.json.parent.mkdir(exist_ok=True, parents=True)
            with args.json.open("w", encoding="utf-8") as out:
                json.dump(
                    {"config": config, "system": system_info(), "results": results},
                    out,
                    indent=2,
                    allow_nan=False,
                )
                out.write("\n")
    except (ValueError, OSError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
