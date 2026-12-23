"""Direct edits must be local to their branch and reproducible across receivers."""

import unittest

import numpy as np

from airtest import mixture
from capacity import score
from decode import models
from key_edit import edit_fast
from stream import StreamDecoder
from time_edit import edit_timing


class WeightTests(unittest.TestCase):
    def test_original_weights_survive_edits(self):
        original = {k: v.copy() for k, v in models().items()}
        fast = edit_fast(models())
        timing = edit_timing(models())

        def changed(bank, k):
            return np.count_nonzero(bank[k] != original[k])

        self.assertEqual(sum(changed(fast, k) for k in fast), 241)
        self.assertEqual(changed(fast, "key0w"), 240)
        self.assertEqual(changed(timing, "time4w"), 3)
        np.testing.assert_array_equal(fast["key0w"][:, :2], original["key0w"][:, :2])
        for name in original:
            np.testing.assert_array_equal(models()[name], original[name])

    def test_isolated_signal_gets_original_weights(self):
        x, _ = mixture(count=1, seconds=10, speed=100, seed=91)
        d = StreamDecoder()
        ref = StreamDecoder(baseline=True)
        force = StreamDecoder(force_edit=True)
        self.assertEqual(d.feed(x), ref.feed(x))
        force.feed(x)
        self.assertEqual(d.tracks[0].factor, 2)
        self.assertFalse(d.tracks[0].use_edit)
        self.assertTrue(force.tracks[0].use_edit)
        with self.assertRaises(ValueError):
            StreamDecoder(force_edit=True, baseline=True)

    def test_fast_branch_only(self):
        def receive(x, baseline):
            d = StreamDecoder(12000, channels=48, baseline=baseline)
            return d.feed(x) + d.finish()

        x, labels = mixture(count=38, seconds=11, speed=100, seed=89)
        old = score(labels, receive(x, True))
        new = score(labels, receive(x, False))
        self.assertLess(new["edits"], old["edits"])
        self.assertEqual(new["missing"], 0)
        x, _ = mixture(count=3, seconds=9, speed=60, seed=89)
        self.assertEqual(receive(x, True), receive(x, False))


if __name__ == "__main__":
    unittest.main()
