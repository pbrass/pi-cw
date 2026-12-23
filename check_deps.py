"""Check a pi-cw installation without requiring a working scientific stack."""

import argparse
import importlib
import re
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
RUNTIME = ("numpy", "scipy", "websockets")
# These are simple inclusive release floors and exclusive major-version caps.
# The tests check them against both pip requirements files.
PACKAGES = {
    "numpy": ("2.1", 3, "numpy"),
    "scipy": ("1.14", 2, "scipy.signal"),
    "websockets": ("14", 17, "websockets.sync.client"),
    "pyarrow": ("18", None, "pyarrow.parquet"),
    "rapidfuzz": ("3.10", None, "rapidfuzz.distance.Levenshtein"),
    "torch": ("2.6", 3, "torch.nn"),
}


def spec(name):
    floor, ceiling, _ = PACKAGES[name]
    return f"{name}>={floor}" + (f",<{ceiling}" if ceiling else "")


def require(*packages, models=False, tools=()):
    """Exit with one actionable diagnostic before a CLI starts work."""
    if sys.version_info < (3, 11):
        raise SystemExit(
            "pi-cw needs Python 3.11 or newer. Select it with PYTHON=python3.11 ./setup.sh."
        )
    problems = []
    missing = []
    versions = {}
    for name in packages:
        floor, ceiling, probe = PACKAGES[name]
        try:
            version = str(importlib.import_module(name).__version__)
            release = re.match(r"(\d+)(?:\.(\d+))?", version)
            if not release:
                raise ImportError(f"unknown version {version}")
            major, minor = map(int, release.groups("0"))
            if (major, minor) < tuple(map(int, floor.split("."))) or (
                ceiling and major >= ceiling
            ):
                raise ImportError(f"found incompatible version {version}")
            importlib.import_module(probe)
            versions[name] = version
        except (ImportError, OSError, AttributeError, ValueError) as exc:
            detail = (
                "missing"
                if isinstance(exc, ModuleNotFoundError) and exc.name == name
                else str(exc).strip()
            )
            problems.append(f"{spec(name)} — {detail}")
            missing.append(name)

    if models:
        for filename in ("key.npz", "time.npz"):
            if not (ROOT / filename).is_file():
                problems.append(
                    f"Missing model {filename}. Restore it from the repository."
                )
    for tool in tools:
        if not shutil.which(tool):
            problems.append(
                f"Missing {tool} on PATH. On Debian or Ubuntu run sudo apt install {tool}."
            )
    if problems:
        if any(name in RUNTIME for name in missing):
            problems.append(
                "Run ./setup.sh in the checkout, then use .venv/bin/python or run . .venv/bin/activate"
            )
        extras = [name for name in missing if name not in RUNTIME]
        if extras:
            choices = " ".join(f"'{spec(name)}'" for name in extras)
            problems.append(
                f"In the activated environment run python -m pip install {choices}"
            )
        raise SystemExit("pi-cw dependency check failed\n  " + "\n  ".join(problems))
    return versions


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--training", action="store_true", help="Also check PyTorch, PyArrow and curl"
    )
    parser.add_argument(
        "--benchmarks",
        action="store_true",
        help="Also check PyArrow, RapidFuzz, curl and FFmpeg",
    )
    args = parser.parse_args()
    packages = list(RUNTIME)
    tools = []
    if args.training or args.benchmarks:
        packages.append("pyarrow")
        tools.append("curl")
    if args.training:
        packages.append("torch")
    if args.benchmarks:
        packages.append("rapidfuzz")
        tools.append("ffmpeg")
    versions = require(*packages, tools=tools, models=True)

    from zipfile import BadZipFile

    from decode import models

    try:
        models()
    except (BadZipFile, OSError, ValueError, EOFError) as exc:
        raise SystemExit(
            f"pi-cw could not load key.npz and time.npz. Restore the models from Git. {exc}"
        ) from None

    print(f"pi-cw ready on Python {sys.version.split()[0]} ({sys.executable})")
    print(", ".join(f"{name} {version}" for name, version in versions.items()))
    print("Loaded key.npz and time.npz")
    for tool in ("ffmpeg", "curl"):
        if not shutil.which(tool):
            purpose = "compressed audio" if tool == "ffmpeg" else "dataset downloads"
            print(f"Optional {tool} unavailable for {purpose}.")


if __name__ == "__main__":
    main()
