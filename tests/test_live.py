"""Exercise the CLI end to end with one local USB receiver and a PCM file."""

import json
import os
import subprocess
import sys
import unittest
import wave
from collections import defaultdict
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from airtest import distance, mixture
from tests.test_kiwi import HANDSHAKE, packet, receiver

ROOT = Path(__file__).resolve().parents[1]
RATE = 12000
SECONDS = 12
DIAL = 7020


def run_cli(*args, password=""):
    # Never route loopback mock traffic through a system proxy.
    env = {
        **os.environ,
        "OPENBLAS_NUM_THREADS": "1",
        "OMP_NUM_THREADS": "1",
        "NO_PROXY": "127.0.0.1",
        "no_proxy": "127.0.0.1",
        "KIWI_PASSWORD": password,
    }
    return subprocess.run(
        [sys.executable, "-B", "live.py", *map(str, args), "--json"],
        cwd=ROOT,
        capture_output=True,
        text=True,
        timeout=40,
        env=env,
        check=False,
    )


class LiveTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        pcm, cls.labels = mixture(
            count=4, seconds=SECONDS, rate=RATE, variant="mixed", seed=42
        )
        cls.pcm = np.rint(pcm * 32767).astype("<i2")

    def check_transcripts(self, result, *, radio):
        self.assertEqual(result.returncode, 0, result.stderr)
        tracks = defaultdict(list)
        last_update = 0
        for line in result.stdout.splitlines():
            row = json.loads(line)
            self.assertIsInstance(row["track"], int)
            self.assertIsInstance(row["text"], str)
            self.assertTrue(row["text"])
            self.assertLessEqual(last_update, row["at"])
            last_update = row["at"]
            self.assertTrue(0 <= row["start"] <= row["end"] <= row["at"] <= SECONDS)
            if radio:
                self.assertAlmostEqual(
                    row["rf_khz"], DIAL + row["hz"] / 1000, delta=0.001
                )
            else:
                self.assertNotIn("rf_khz", row)
            chunks = tracks[row["track"]]
            if chunks:
                self.assertGreater(row["start"], chunks[-1]["end"])
            chunks.append(row)

        self.assertEqual(len(tracks), len(self.labels))
        # Match by pitch alone. Appending the raw chunks must preserve every
        # word separator without replaying the overlapping decode windows.
        ordered = sorted(tracks.values(), key=lambda rows: rows[0]["hz"])
        for label, chunks in zip(self.labels, ordered, strict=True):
            with self.subTest(hz=label["hz"]):
                self.assertLess(chunks[0]["at"], SECONDS / 2)
                self.assertGreater(chunks[-1]["at"], SECONDS / 2)
                for row in chunks:
                    self.assertAlmostEqual(row["hz"], label["hz"], delta=6)
                    self.assertAlmostEqual(row["wpm"], label["wpm"], delta=5)
                text = "".join(row["text"] for row in chunks)
                ref = label["text"]
                self.assertLessEqual(distance(ref, text) / len(ref), 0.05, (ref, text))

    def run_receiver(self, *segments):
        messages = HANDSHAKE.copy()
        sequence = 0
        for pcm in segments:
            for start in range(0, len(pcm), 512):
                messages.append(packet(sequence, *pcm[start : start + 512]))
                sequence += 1
            sequence += 1  # A missing packet between successive segments.
        with receiver(messages, wait=True) as (port, seen):
            result = run_cli(
                "kiwi",
                "127.0.0.1",
                "--port",
                port,
                "--freq",
                DIAL,
                "--duration",
                SECONDS,
            )
        self.assertIn("SET mod=usb low_cut=100 high_cut=4900 freq=7020.000", seen)
        return result

    def test_kiwi(self):
        self.check_transcripts(self.run_receiver(self.pcm), radio=True)

    def test_packet_loss_starts_new_track_without_rewinding(self):
        pcm, labels = mixture(count=1, seconds=SECONDS / 2, rate=RATE, variant="clean")
        audio = np.rint(pcm * 32767).astype("<i2")
        result = self.run_receiver(audio, audio)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("discontinuity", result.stderr.lower())
        tracks = defaultdict(list)
        for row in map(json.loads, result.stdout.splitlines()):
            tracks[row["track"]].append(row)
        self.assertEqual(len(tracks), 2)
        before, after = tracks.values()
        self.assertLessEqual(before[-1]["end"], SECONDS / 2)
        self.assertGreater(after[0]["start"], SECONDS / 2)
        self.assertEqual("".join(row["text"] for row in after), labels[0]["text"])

    def test_wav(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp, "four stations.wav")
            with wave.open(str(path), "wb") as out:
                out.setparams((1, 2, RATE, 0, "NONE", "not compressed"))
                out.writeframes(self.pcm.tobytes())
            result = run_cli("wav", path)
        self.check_transcripts(result, radio=False)

    def test_busy_receiver_fails_cleanly(self):
        with receiver([b"MSG too_busy=4"]) as (port, _):
            result = run_cli("kiwi", "127.0.0.1", "--port", port, "--freq", DIAL)
        self.assertNotEqual(result.returncode, 0)
        self.assertEqual(result.stdout, "")
        self.assertIn("busy", result.stderr.lower())
        self.assertNotIn("Traceback", result.stderr)

    def test_password_requires_tls(self):
        password = "mock-receiver-secret"
        result = run_cli(
            "kiwi", "127.0.0.1", "--port", 0, "--freq", DIAL, password=password
        )
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("--tls", result.stderr)
        self.assertNotIn(password, result.stderr + result.stdout)


if __name__ == "__main__":
    unittest.main()
