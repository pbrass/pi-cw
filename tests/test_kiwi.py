"""Offline protocol and transport checks. No public receiver is needed."""

import struct
import threading
import unittest
from contextlib import contextmanager
from unittest.mock import patch

import numpy as np
from websockets.exceptions import WebSocketException
from websockets.sync.server import serve

import kiwi

EXPECT_SETUP = object()
HANDSHAKE = [
    b"MSG sample_rate=12000.032",
    b"MSG badp=0 version_maj=1 freq_offset=0 bandwidth=30000000",
    "MSG audio_rate=12000",
    EXPECT_SETUP,
]


def packet(seq, *values, flags=0):
    header = b"SND" + struct.pack("<BI", flags, seq) + b"\x03\x50"
    return header + np.array(values, dtype="<i2" if flags & 128 else ">i2").tobytes()


@contextmanager
def receiver(messages, *, wait=False):
    """Keep the local server open until the client closes or a test times out."""
    seen = []
    done = threading.Event()
    errors = []

    def handler(ws):
        try:
            seen.extend([ws.request.path, ws.recv(timeout=2)])
            for msg in messages:
                if msg is EXPECT_SETUP:
                    while seen[-1] != "SET keepalive":
                        seen.append(ws.recv(timeout=2))
                else:
                    ws.send(msg)
            if wait:
                seen.extend(ws)
        except (WebSocketException, OSError) as exc:
            errors.append(exc)
        finally:
            done.set()

    with serve(handler, "127.0.0.1", 0) as server:
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            yield server.socket.getsockname()[1], seen
        finally:
            server.shutdown()
            thread.join(timeout=2)
            if not done.wait(2):
                raise AssertionError("KiwiSDR mock still waiting for client")
            if errors:
                raise errors[0]


class KiwiTests(unittest.TestCase):
    def test_receive_and_detect_loss(self):
        messages = HANDSHAKE + [
            packet(0xFFFFFFFF, -32768, 0, 32767, flags=0x05),
            packet(0, 123, 456, -12, flags=0x80),
            b"MSG unrelated=ignored",
            packet(2, 0, 1, 2),
            packet(3, 4, 5, 6, flags=0x20),
            packet(4, 7, 8, 9),
        ]
        with receiver(messages, wait=True) as (port, seen):
            out = list(
                kiwi.blocks("127.0.0.1", port, freq_khz=7025.5, duration=14 / 12000)
            )
        self.assertRegex(seen[0], r"^/[0-9]+/SND$")
        self.assertEqual(seen[1], "SET auth t=kiwi p=")
        self.assertIn("SET AR OK in=12000 out=44100", seen)
        self.assertIn("SET ident_user=pi-cw", seen)
        self.assertIn("SET compression=0", seen)
        self.assertIn("SET mod=usb low_cut=100 high_cut=4900 freq=7025.500", seen)
        self.assertEqual([r for r, _, _ in out], [12000] * 5)
        self.assertEqual([d for _, _, d in out], [False, False, True, True, False])
        self.assertEqual(out[0][1].dtype, np.float32)
        np.testing.assert_array_equal(out[0][1], [-1, 0, 32767 / 32768])
        np.testing.assert_array_equal(out[1][1] * 32768, [123, 456, -12])
        np.testing.assert_array_equal(out[-1][1] * 32768, [7, 8])

    def test_alternate_rate_and_protected_receiver(self):
        messages = [
            b"MSG badp=0 freq_offset=10000.5 audio_rate=20250",
            b"MSG sample_rate=20250.1",
            EXPECT_SETUP,
            packet(1, 123),
        ]
        with receiver(messages, wait=True) as (port, seen):
            stream = kiwi.blocks(
                "127.0.0.1",
                port,
                freq_khz=14000.5,
                low=200,
                high=6000,
                password="test #+%",
                name="test op",
            )
            self.assertEqual(next(stream)[0], 20250)
            stream.close()
        self.assertEqual(seen[1], "SET auth t=prot p=test%20%23%2B%25")
        self.assertIn("SET AR OK in=20250 out=44100", seen)
        self.assertIn("SET ident_user=test%20op", seen)
        self.assertIn("SET mod=usb low_cut=200 high_cut=6000 freq=4000.000", seen)

    def test_receiver_errors(self):
        for packet_in, error in [
            (b"MSG too_busy=4", "busy"),
            ("MSG x=1 badp=1", "authentication"),
            (b"MSG down=0", "offline"),
            (b"MSG ip_limit=60,127.0.0.1", "time limit"),
            (b"MSG sample_rate=NaN", "invalid sample_rate"),
            (b"MSG audio_rate=oops", "invalid audio_rate"),
            (b"MSG sample_rate=8000 audio_rate=8000", "Nyquist"),
            (packet(1, 1), "incomplete handshake"),
            (b"garbage", "unexpected"),
        ]:
            with (
                self.subTest(packet_in=packet_in),
                receiver([packet_in]) as (port, _),
                self.assertRaisesRegex(kiwi.KiwiError, error),
            ):
                next(kiwi.blocks("127.0.0.1", port, freq_khz=7000))

    def test_malformed_audio(self):
        for bad, error in [
            (b"SND", "malformed"),
            (packet(1, 12) + b"x", "malformed"),
            (packet(1, 12, flags=0x10), "compressed"),
            (packet(1, 12, flags=0x08), "stereo"),
            (b"MSG sample_rate=20249", "changed"),
        ]:
            with (
                self.subTest(error=error),
                receiver(HANDSHAKE + [bad]) as (port, _),
                self.assertRaisesRegex(kiwi.KiwiError, error),
            ):
                next(kiwi.blocks("127.0.0.1", port, freq_khz=7000))

    def test_timeout_and_closed(self):
        for wait, error in [(True, "timeout"), (False, "closed")]:
            with (
                self.subTest(wait=wait),
                receiver([b"MSG badp=0"], wait=wait) as (port, _),
                self.assertRaisesRegex(kiwi.KiwiError, error),
            ):
                next(kiwi.blocks("127.0.0.1", port, freq_khz=7000, timeout=0.25))

    @patch("kiwi.connect")
    def test_bad_inputs_before_connect(self, connect):
        for kw in [{"low": -1}, {"high": 100}, {"duration": -1}, {"timeout": 0}]:
            with self.subTest(kw=kw), self.assertRaises(ValueError):
                next(kiwi.blocks("localhost", freq_khz=7000, **kw))
        connect.assert_not_called()


if __name__ == "__main__":
    unittest.main()
