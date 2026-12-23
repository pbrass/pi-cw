"""Verify the overlay experiment offline using generated tones only."""

import unittest
from unittest.mock import patch

import numpy as np

from overlays import (
    GAP,
    HIGH,
    LOW,
    RATE,
    SOURCE_RATE,
    accelerate,
    baseband,
    evaluate,
    mix,
    pack,
)


def tone(hz=705):
    return np.sin(2 * np.pi * hz * np.arange(SOURCE_RATE) / SOURCE_RATE)


class OverlayTests(unittest.TestCase):
    def test_resample_preserves_tuning_and_normalizes_gain(self):
        a = baseband(tone())
        b = baseband(tone() * 0.04)
        self.assertEqual(a.shape, (RATE,))
        np.testing.assert_allclose(a, b, atol=1e-6)
        self.assertAlmostEqual(np.mean(abs(a) ** 2), 1.0, places=5)
        self.assertEqual(np.argmax(abs(np.fft.fft(a))), 5)
        # A second carrier 500 Hz above the passband center should disappear.
        c = baseband(tone() + tone(1200))
        np.testing.assert_allclose(a[400:-400], c[400:-400], atol=1e-3)
        with self.assertRaises(ValueError):
            baseband(np.zeros(SOURCE_RATE))

    def test_accelerated_playback_keeps_the_reference(self):
        station = pack([("CQ", 60, tone())], 1, seconds=2.4)
        z, label = accelerate(station)[0]
        self.assertEqual(len(z), round(1.6 * RATE))
        self.assertEqual(label["text"], "CQ")
        self.assertEqual(label["wpm"], 90)
        self.assertEqual(station[0][1]["wpm"], 60)
        self.assertAlmostEqual(label["clip_s"], 2.0 / 3)

    def test_prefix_no_repeats_and_whole_clips(self):
        clips = [(str(i), 60 + i, tone()) for i in range(12)]
        packed = pack(clips, 4, seconds=4, seed=12)
        prefix = pack(clips, 1, seconds=4, seed=12)
        np.testing.assert_array_equal(packed[0][0], prefix[0][0])
        self.assertEqual(packed[0][1], prefix[0][1])
        texts = []
        for z, label in packed:
            self.assertEqual(len(z), 4 * RATE)
            self.assertEqual(label["clips"], 2)
            self.assertEqual(label["clip_s"], 2.0)
            texts += label["text"].split()
            # One zero-valued sample on each side belongs to the cosine tapers.
            self.assertEqual(np.diff(np.flatnonzero(z)).max(), round(GAP * RATE) + 3)
        self.assertEqual(len(set(texts)), 8)
        with self.assertRaises(ValueError):
            pack(clips[:1], 2, seconds=4)
        with self.assertRaises(ValueError):
            pack(clips, 1, seconds=0.2)

    def test_single_mixture_and_no_saved_transcripts(self):
        clips = [(f"SAMPLE{i}", 65, tone()) for i in range(6)]
        packed = pack(clips, 2, seconds=4)
        pcm, labels = mix(packed)
        self.assertEqual(pcm.shape, (4 * RATE,))
        self.assertEqual(pcm.dtype, np.float32)
        self.assertAlmostEqual(abs(pcm).max(), 0.95, places=5)
        for hz in (LOW, HIGH):
            power = abs(np.fft.rfft(pcm))
            self.assertEqual(np.argmax(power[(hz - 10) * 4 : (hz + 10) * 4]) / 4, 15)
        rows = [
            {"track": i, "hz": r["hz"] + 5, "text": r["text"]}
            for i, r in enumerate(labels)
        ]
        with patch("overlays.measure", return_value=(rows, {})) as replay:
            result = evaluate(packed)
        self.assertEqual(replay.call_count, 1)
        data, decoder, _ = replay.call_args.args
        np.testing.assert_array_equal(data, pcm)
        self.assertEqual(decoder.limit, 48)
        self.assertFalse(decoder.pitches)
        self.assertIsNone(decoder.wpm)
        self.assertEqual(result["edits"], 0)
        self.assertNotIn("SAMPLE", str(result))


if __name__ == "__main__":
    unittest.main()
