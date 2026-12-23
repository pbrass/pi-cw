"""Offline checks for independent wideband CW fixtures."""

import unittest

import numpy as np

from airtest import distance, mixture
from stress import _key


class MixtureTests(unittest.TestCase):
    def test_distinct_tones_and_quiet_margins(self):
        pcm, labels = mixture(4, 8, 12000, 400, 4300, variant="clean")
        self.assertEqual(pcm.dtype, np.float32)
        self.assertEqual(pcm.shape, (96000,))
        self.assertFalse(np.any(pcm[:1800]))
        self.assertFalse(np.any(pcm[-8500:]))
        self.assertEqual(len({r["text"] for r in labels}), 4)
        centers = [r["hz"] for r in labels]
        self.assertEqual(centers, [400, 1700, 3000, 4300])
        spectrum = np.abs(np.fft.rfft(pcm))
        peaks = np.sort(np.argpartition(spectrum, -4)[-4:]) / 8
        np.testing.assert_allclose(peaks, centers, atol=0.125)

    def test_single_station_sends_entire_label(self):
        pcm, labels = mixture(1, 11, 12000, 400, 2600, speed=80, variant="clean")
        self.assertEqual(labels[0]["hz"], 1500)
        # Energy over one carrier cycle distinguishes on and off intervals.
        power = np.convolve(pcm**2, np.ones(8) / 8, mode="same")
        edges = np.flatnonzero(np.diff(power > 0.95**2 / 8))
        spans = _key(labels[0]["text"], 80)
        np.testing.assert_allclose(np.diff(edges) / 12000, spans, atol=0.0005)

    def test_reproducible_variants(self):
        for variant in ("radio", "mixed"):
            with self.subTest(variant=variant):
                a, labels = mixture(seconds=7, seed=7, variant=variant)
                b, other = mixture(seconds=7, seed=7, variant=variant)
                np.testing.assert_array_equal(a, b)
                self.assertEqual(labels, other)
                self.assertTrue(np.isfinite(a).all())
                self.assertAlmostEqual(np.abs(a).max(), 0.95, places=5)
                speeds = {r["wpm"] for r in labels}
                if variant == "mixed":
                    self.assertEqual(len(speeds), len(labels))
                    self.assertTrue(all(36 <= s <= 60 for s in speeds))
                else:
                    self.assertEqual(speeds, {60})
                self.assertNotEqual(
                    labels, mixture(seconds=7, seed=8, variant=variant)[1]
                )

    def test_nominal_signal_to_noise(self):
        # Recover the scale of the same faded signal using a near-noiseless run.
        x, labels = mixture(1, 12, snr=12)
        y, other = mixture(1, 12, snr=140)
        self.assertEqual(labels, other)
        y = y.astype(float) / 0.95
        gain = np.sum(x * y) / np.sum(y * y)
        noise_power = np.mean((x / gain - y) ** 2) * 2500 / 6000
        self.assertAlmostEqual(10 * np.log10(0.5 / noise_power), 12, delta=0.4)

    def test_invalid_parameters(self):
        for bad in (
            {"count": 0},
            {"seconds": 0.001},
            {"rate": 3000},
            {"high": 6000},
            {"low": 4600},
            {"speed": 0},
            {"speed": np.nan},
            {"variant": "unknown"},
        ):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                mixture(**bad)

    def test_distance(self):
        for a, b, n in (
            ("KITTEN", "SITTING", 3),
            ("CQ DE", "CQDE", 1),
            ("", "QSO", 3),
            ("TU", "TU", 0),
        ):
            self.assertEqual(distance(a, b), n)
            self.assertEqual(distance(b, a), n)


if __name__ == "__main__":
    unittest.main()
