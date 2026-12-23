"""Exercise setup diagnostics without network, pip, or changing the active environment."""

import os
import subprocess
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

import check_deps

ROOT = Path(__file__).resolve().parents[1]


def cli(*args, **env):
    return subprocess.run(
        args,
        cwd=ROOT,
        text=True,
        capture_output=True,
        timeout=40,
        env={**os.environ, "PYTHONPATH": "", "OPENBLAS_NUM_THREADS": "1", **env},
    )


class SetupTests(unittest.TestCase):
    def check_error(self, result, *strings):
        self.assertNotEqual(result.returncode, 0)
        self.assertNotIn("Traceback", result.stderr)
        for expected in strings:
            self.assertIn(expected, result.stderr)

    def test_bounds_match_pip(self):
        def specs(path):
            return {
                line
                for line in (ROOT / path).read_text().splitlines()
                if line and not line.startswith(("#", "-"))
            }

        runtime = specs("requirements.txt")
        self.assertEqual(runtime, set(map(check_deps.spec, check_deps.RUNTIME)))
        self.assertEqual(
            runtime | specs("training-requirements.txt"),
            set(map(check_deps.spec, check_deps.PACKAGES)),
        )

    def test_report_missing_packages_without_site_packages(self):
        for script, args, expected in (
            ("live.py", ["kiwi", "unused.invalid", "--freq", "7020"], "websockets"),
            ("decode.py", ["demo.wav"], "scipy"),
            ("capacity.py", [], "numpy"),
            ("overlays.py", [], "pyarrow"),
            ("train_time.py", [], "torch"),
        ):
            with self.subTest(script=script):
                self.check_error(
                    cli(sys.executable, "-S", script, *args),
                    expected,
                    "missing",
                    "./setup.sh",
                )

    def test_version_and_broken_extension(self):
        with patch(
            "check_deps.importlib.import_module",
            return_value=SimpleNamespace(__version__="13.1"),
        ):
            with self.assertRaisesRegex(SystemExit, "websockets>=14,<17.*13.1"):
                check_deps.require("websockets")
        with patch(
            "check_deps.importlib.import_module",
            side_effect=OSError("libexample.so unavailable"),
        ):
            with self.assertRaisesRegex(SystemExit, "scipy.*libexample.so"):
                check_deps.require("scipy")

    def test_missing_model(self):
        with TemporaryDirectory() as tmp, patch.object(check_deps, "ROOT", Path(tmp)):
            with self.assertRaisesRegex(SystemExit, "Missing model key.npz"):
                check_deps.require(models=True)

    def test_optional_tools(self):
        with TemporaryDirectory() as tmp:
            bad = Path(tmp, "sample.mp3")
            bad.touch()
            self.check_error(
                cli(sys.executable, "decode.py", bad, PATH=""), "apt install ffmpeg"
            )
            self.check_error(
                cli(sys.executable, "fetch.py", "index", "--data", tmp, PATH=""),
                "apt install curl",
            )
            wav = cli(sys.executable, "live.py", "wav", "demo.wav", PATH="")
            self.assertEqual(wav.returncode, 0, wav.stderr)

    def test_setup_missing_python_and_invalid_venv(self):
        with TemporaryDirectory() as tmp:
            script = Path(tmp, "setup.sh")
            script.write_bytes((ROOT / "setup.sh").read_bytes())
            self.check_error(
                cli("/bin/sh", script, PYTHON="nonexistent-picw-interpreter"),
                "Cannot find",
                "python3-venv",
            )
            Path(tmp, ".venv").mkdir()
            self.check_error(cli("/bin/sh", script), "Invalid .venv")


if __name__ == "__main__":
    unittest.main()
