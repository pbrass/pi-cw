"""Small, offline regression tests for the exported models and audio path."""

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

if __name__ == "__main__":
    from check_deps import require

    require("numpy", "scipy", models=True)

import numpy as np
from decode import decode, models
from follow import follow
from radio import audio
from scipy.io import wavfile
from scipy.signal import resample_poly
from stress import _key, _tone


class DecoderTests(unittest.TestCase):
    def test_weights(self):
        self.assertEqual(sum(v.size for v in models().values()), 18894)

    def test_tempo_and_pitch(self):
        for wpm, hz in [
            (6, 370),
            (20, 710),
            (40, 1160),
            (70, 515),
            (85, 1125),
            (100, 900),
        ]:
            with self.subTest(wpm=wpm, hz=hz):
                t = "CQ K9Z/7 DE N0ABC 5NN?"
                x = _tone(_key(t, wpm), hz)
                self.assertEqual(decode(x)["text"], t)

    def test_turns(self):
        pieces = follow(audio(Path(__file__).with_name("demo.wav")), decode)
        self.assertEqual(
            [q["text"] for q in pieces], ["CQ CQ DE W4ABC K", "W4ABC DE K7XYZ 5NN 73"]
        )
        for r, hz in zip(pieces, [655, 850]):
            self.assertLess(abs(r["hz"] - hz), 5.0)

    def test_input(self):
        self.assertFalse(decode(np.zeros(8000))["text"])
        self.assertFalse(
            decode(np.random.default_rng(3).standard_normal(16000))["text"]
        )
        with self.assertRaises(ValueError):
            decode(np.asarray([float("nan")]))
        with self.assertRaises(ValueError):
            decode(np.zeros((100, 2)))

    def test_word_spacing(self):
        t = "CQ CQ DE W1AW K"
        self.assertEqual(decode(_tone(_key(t, 18, effective=5), 801))["text"], t)

    def test_ambiguity(self):
        # Three equal tones separated by equal gaps have multiple valid readings.
        self.assertEqual(decode(_tone(_key("TTT", 35), 700), wpm=35)["text"], "TTT")

    def test_stereo(self):
        with TemporaryDirectory() as folder:
            path = Path(folder) / "music.wav"
            x = resample_poly(_tone(_key("SOS 123", 50), 550), 6, 1)
            wavfile.write(
                path, 48000, (30000 * np.stack([x, 0.4 * x], axis=1)).astype("<i2")
            )
            self.assertEqual(decode(audio(path))["text"], "SOS 123")


if __name__ == "__main__":
    unittest.main()
