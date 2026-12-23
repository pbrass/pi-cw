"""Tests for receiver-blind scoring and timing in the capacity sweep."""

import unittest
from unittest.mock import Mock, patch

import numpy as np

from capacity import BLOCK, RATE, measure, passed, score


class CapacityTests(unittest.TestCase):
    def test_frequency_median_and_verbatim_text(self):
        labels = [{"hz": 400, "text": "CQ DE N0CW"}]
        rows = [
            {"track": 9, "hz": 401, "text": "CQ"},
            {"track": 9, "hz": 600, "text": " DE"},
            {"track": 9, "hz": 399, "text": " N0CW"},
        ]
        result = score(labels, rows)
        self.assertEqual(result["valid"], 1)
        self.assertEqual(result["stations"][0]["observed_hz"], 401)
        self.assertEqual(result["edits"], 0)

    def test_one_to_one_maximizes_matches_before_minimizing_offset(self):
        labels = [{"hz": 300, "text": "A"}, {"hz": 330, "text": "B"}]
        rows = [
            {"track": 4, "hz": 305, "text": "A"},
            {"track": 3, "hz": 280, "text": "B"},
        ]
        result = score(labels, rows)
        self.assertEqual(result["missing"], 0)
        self.assertEqual(result["spurious"], 0)
        # 305 Hz must match 330, even though the text matches the 300 Hz station.
        self.assertEqual([s["track"] for s in result["stations"]], [3, 4])
        self.assertEqual(result["cer"], 1)

    def test_missing_unmatched_and_fragmented_tracks(self):
        labels = [{"hz": 300, "text": "CQ"}, {"hz": 600, "text": "XYZ"}]
        missing = score(labels, [])
        self.assertEqual(missing["missing"], 2)
        self.assertEqual(missing["cer"], 1)
        rows = [
            {"track": 10, "hz": 304, "text": "C"},
            {"track": 11, "hz": 307, "text": "Q"},
            {"track": 3, "hz": 625.01, "text": "XYZ"},
        ]
        result = score(labels, rows)
        self.assertEqual(result["missing"], 1)
        self.assertEqual(result["spurious"], 2)
        self.assertEqual(result["extra_chars"], 4)
        self.assertEqual(result["edits"], 1 + 3 + 4)
        self.assertEqual(result["cer"], 8 / 5)
        self.assertEqual(result["worst_cer"], 1)

    def test_five_percent_inclusive(self):
        labels = [{"hz": 500, "text": "A" * 20}]
        rows = [{"track": 1, "hz": 525, "text": "A" * 19}]
        self.assertEqual(score(labels, rows)["valid"], 1)

    def test_throughput_and_copy_must_both_pass(self):
        row = dict(
            count=2, valid=2, updates=10, missed_deadlines=0, missing=0, spurious=0
        )
        self.assertTrue(passed(row))
        for key, value in [
            ("valid", 1),
            ("updates", 0),
            ("missed_deadlines", 1),
            ("missing", 1),
            ("spurious", 1),
        ]:
            self.assertFalse(passed({**row, key: value}))

    def test_deadlines_carry_backlog_and_exclude_flush(self):
        # Fake 1.4, 0.7 and 0.5 second updates. The second is still late.
        decoder = Mock(max_active=3)
        decoder.feed.return_value = []
        decoder.finish.return_value = ["tail"]
        samples = np.zeros(RATE * 3 + 20, dtype=np.float32)
        clock = [0, 0, 1.4, 1.4, 2.1, 2.1, 2.6, 2.6, 2.61, 4.61]
        with patch("capacity.time.perf_counter", side_effect=clock):
            rows, result = measure(samples, decoder, 1.0)
        self.assertEqual(rows, ["tail"])
        decoder.finish.assert_called_once()
        sizes = [len(c.args[0]) for c in decoder.feed.call_args_list]
        self.assertEqual(sum(sizes), len(samples))
        self.assertEqual(max(sizes), BLOCK)
        self.assertEqual(result["updates"], 3)
        self.assertEqual(result["missed_deadlines"], 2)
        self.assertAlmostEqual(result["max_late_ms"], 400)
        self.assertAlmostEqual(result["flush_ms"], 2000)
        self.assertAlmostEqual(result["p95_ms"], 1330)
        self.assertAlmostEqual(result["wall_rtf"], 4.61 * RATE / len(samples))


if __name__ == "__main__":
    unittest.main()
