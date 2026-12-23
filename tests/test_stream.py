"""Check receiver state across packet boundaries and discontinuities."""

import unittest
from unittest.mock import patch

import numpy as np

from airtest import mixture
from stream import StreamDecoder
from stress import _key, _tone


class StreamTests(unittest.TestCase):
    def test_packetization_and_end_of_stream(self):
        x, labels = mixture(3, 16.3, 11999, speed=90, seed=311)
        a = StreamDecoder(11999)
        b = StreamDecoder(11999)
        rows = a.feed(x) + a.finish()
        self.assertEqual(len({r["track"] for r in rows}), len(labels))
        chunks = []
        for block in np.array_split(x, 389):
            chunks.extend(b.feed(block))
        self.assertEqual(rows, chunks + b.finish())
        self.assertEqual(b.used, 6 * b.rate)
        self.assertEqual(b.finish(), [])
        with self.assertRaises(ValueError):
            b.feed([0.0])

    def test_no_carrier(self):
        rng = np.random.default_rng(2)
        for pitches in (None, [700]):
            for samples in (
                np.zeros(80000),
                0.1 * rng.standard_normal(240000),
                np.sin(np.arange(80000) * (2 * np.pi * 700 / 8000)),
            ):
                dec = StreamDecoder(8000, pitches=pitches)
                self.assertEqual(dec.feed(samples) + dec.finish(), [])

    def test_short_burst_after_a_long_pause(self):
        for speed in (30, 60, 90):
            samples = np.pad(_tone(_key("CQ", speed), 700), (64000, 80000))
            dec = StreamDecoder(8000)
            rows = dec.feed(samples) + dec.finish()
            self.assertEqual("".join(r["text"] for r in rows), "CQ")

    def test_reacquire_after_fade_but_expire_after_silence(self):
        dec = StreamDecoder()
        tones = [(730.0, 20.0)]
        with patch(
            "stream.find_tones", side_effect=[tones, [], [], tones, [], [], [], tones]
        ):
            ids = []
            for second in range(1, 9):
                dec._track(np.zeros(18000), second)
                ids.append([track.uid for track in dec.tracks])
            self.assertEqual(ids, [[1], [1], [1], [1], [1], [1], [], [2]])

    def test_three_second_updates(self):
        message = "CQ CQ DE W1AW W1AW K"
        samples = _tone(_key(message, 30), 700)
        for pitches in (None, [700]):
            dec = StreamDecoder(8000, step=3, pitches=pitches)
            rows = dec.feed(samples) + dec.finish()
            self.assertEqual(len({r["track"] for r in rows}), 1)
            self.assertEqual("".join(r["text"] for r in rows), message)
        dec = StreamDecoder(8000, pitches=[1200])
        self.assertEqual(dec.feed(samples) + dec.finish(), [])

    def test_nearby_out_of_band_carrier(self):
        x = _tone(_key("CQ DE W1AW K", 45), 700)
        x += 2 * np.sin(2 * np.pi * 630 * np.arange(len(x)) / 8000)
        dec = StreamDecoder(8000, low=650, high=1500)
        rows = dec.feed(x) + dec.finish()
        self.assertTrue(any(abs(r["hz"] - 700) < 2 for r in rows))

    def test_configuration_and_samples(self):
        for kwargs in (
            dict(pitches=[500, 500]),
            dict(channels=0),
            dict(history=2),
            dict(step=0),
            dict(rate=3000),
            dict(rate=8000, high=4900),
        ):
            with self.assertRaises(ValueError):
                StreamDecoder(**kwargs)
        dec = StreamDecoder()
        for bad in ([[0, 0]], [np.nan], [np.inf]):
            with self.assertRaises(ValueError):
                dec.feed(bad)
        self.assertEqual(dec.finish(), [])


if __name__ == "__main__":
    unittest.main()
