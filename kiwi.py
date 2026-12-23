"""Receive one USB passband over a KiwiSDR SND WebSocket.

Wire format and commands follow jks-prv/kiwiclient (kiwi/client.py) and
jks-prv/Beagle_SDR_GPS (rx/rx_sound.cpp and rx/rx_sound_cmd.cpp).
"""

import math
import os
import struct
import time
from contextlib import closing
from urllib.parse import quote

import numpy as np
import websockets
from websockets.exceptions import WebSocketException
from websockets.sync.client import connect


class KiwiError(RuntimeError):
    """The receiver refused the session, stopped sending, or sent invalid data."""


_ERRORS = {
    "too_busy": "receiver busy, no channels free",
    "monitor": "receiver busy, monitoring queue only",
    "exclusive_use": "receiver busy, exclusive use",
    "down": "receiver offline",
    "redirect": "receiver requested a redirect",
    "ip_limit": "receiver time limit reached",
    "inactivity_timeout": "receiver inactivity timeout",
    "password_timeout": "authentication timed out",
    "wb_only": "receiver supports wideband I/Q only",
}


def _metadata(data):
    # Other settings (including long, URL-encoded station descriptions) are
    # irrelevant. Never copy an untrusted message or password into an error.
    fields = {}
    for token in data.split():
        key, _, value = token.partition(b"=")
        key = key.decode("ascii", errors="replace")
        if key in _ERRORS:
            raise KiwiError(_ERRORS[key])
        if key == "badp" and value != b"0":
            if value == b"1":
                raise KiwiError("authentication failed or all open channels busy")
            if value == b"5":
                raise KiwiError("receiver prohibits multiple connections from this IP")
            raise KiwiError("receiver denied authentication")
        if key in ("audio_rate", "sample_rate", "freq_offset", "bandwidth"):
            try:
                number = float(value)
            except ValueError:
                raise KiwiError(f"invalid {key}") from None
            if not math.isfinite(number) or (key != "freq_offset" and number <= 0):
                raise KiwiError(f"invalid {key}")
            fields[key] = number
    return fields


def _sound(packet):
    # SND, flags, sequence (LE), S-meter (BE), signed mono samples (BE by default).
    if len(packet) < 12 or len(packet) % 2:
        raise KiwiError("malformed SND packet")
    flags, sequence = struct.unpack_from("<BI", packet, 3)
    if flags & 0x08:
        raise KiwiError("unexpected stereo/IQ audio")
    if flags & 0x10:
        raise KiwiError("receiver sent compressed audio after PCM request")
    dtype = "<i2" if flags & 0x80 else ">i2"
    pcm = np.frombuffer(packet, dtype=dtype, offset=10).astype(np.float32)
    pcm *= 1.0 / 32768
    return sequence, bool(flags & (0x04 | 0x20)), pcm  # retune or restart


def _receive(ws, freq_khz, low, high, name, password, duration, timeout):
    auth_type = "prot" if password else "kiwi"
    ws.send(f"SET auth t={auth_type} p={quote(password, safe='')}")
    info = {}
    rate = remaining = previous = None
    deadline = time.monotonic() + timeout
    while True:
        wait = deadline - time.monotonic()
        if wait <= 0:
            raise KiwiError("timeout waiting for KiwiSDR audio")
        packet = ws.recv(timeout=wait)
        if isinstance(packet, str):
            packet = packet.encode()
            if not packet.startswith(b"MSG "):
                raise KiwiError("unexpected text frame")
        if packet.startswith(b"MSG "):
            fields = _metadata(packet[4:])
            info.update(fields)
            if rate is not None:
                if round(info["sample_rate"]) != rate:
                    raise KiwiError("sample rate changed during reception")
                continue
            # Firmware can announce the measured rate before authentication
            # and the nominal audio rate after it. Wait for both.
            if "audio_rate" not in info or "sample_rate" not in info:
                continue
            rate = round(info["sample_rate"])
            if high * 2 >= rate:
                raise KiwiError(f"high cut must be below Nyquist at {rate} Hz")
            dial = freq_khz - info.get("freq_offset", 0.0)
            if dial < 0 or dial * 1000 + high > info.get("bandwidth", math.inf):
                raise KiwiError("requested USB passband outside receiver coverage")
            if duration is not None:
                remaining = max(1, round(duration * rate))
            # AR OK acknowledges the nominal rate. 'out' is the customary
            # playback client value and doesn't resample the PCM stream.
            ws.send(f"SET AR OK in={round(info['audio_rate'])} out=44100")
            ws.send(f"SET ident_user={quote(name, safe='')}")
            ws.send("SET compression=0")
            ws.send("SET squelch=0 max=0")
            ws.send(f"SET mod=usb low_cut={low} high_cut={high} freq={dial:.3f}")
            ws.send("SET agc=1 hang=0 thresh=-100 slope=6 decay=1000 manGain=50")
            ws.send("SET keepalive")
            keepalive = time.monotonic() + 1.0
            continue
        if not packet.startswith(b"SND") or rate is None:
            raise KiwiError("unexpected KiwiSDR packet or incomplete handshake")
        seq, restarted, audio = _sound(packet)
        gap = previous is not None and (restarted or seq != (previous + 1) % (1 << 32))
        previous = seq
        if time.monotonic() >= keepalive:
            ws.send("SET keepalive")
            keepalive = time.monotonic() + 1.0
        yield rate, audio[:remaining], gap
        if remaining is not None:
            remaining -= len(audio)
            if remaining <= 0:
                return
        deadline = time.monotonic() + timeout


def blocks(
    host,
    port=8073,
    *,
    freq_khz,
    low=100,
    high=4900,
    tls=False,
    name="pi-cw",
    password="",
    duration=None,
    timeout=10.0,
):
    """Yield (rate_hz, mono_float32, discontinuity) until closed or duration.

    freq_khz is the USB dial in kHz, cuts are Hz above that dial, and
    duration is seconds of received PCM. Reset downstream state on a gap.
    This opens a single channel and never retries. Use TLS for passwords
    on untrusted networks. Closing the generator releases the channel.
    """
    if not host or any(c.isspace() or c in "/?#@" for c in host):
        raise ValueError("expected a KiwiSDR hostname or IP address")
    if not 1 <= port <= 65535 or not math.isfinite(freq_khz) or freq_khz < 0:
        raise ValueError("invalid receiver port or frequency")
    if not 0 <= low < high < math.inf or int(low) != low or int(high) != high:
        raise ValueError("expected integer USB cuts in Hz with 0 <= low < high")
    if not math.isfinite(timeout) or timeout <= 0:
        raise ValueError("timeout must be positive and finite")
    if duration is not None and (not math.isfinite(duration) or duration <= 0):
        raise ValueError("duration must be positive and finite")
    if ":" in host and not host.startswith("["):
        host = f"[{host}]"
    timestamp = (int(time.time()) + os.getpid()) & 0xFFFFFFFF
    uri = f"{'wss' if tls else 'ws'}://{host}:{port}/{timestamp}/SND"
    # Kiwi uses its own keepalive. websockets 15 added automatic pings and
    # proxy discovery to the sync client. Connect directly as on version 14.
    opts = {}
    if int(websockets.__version__.split(".")[0]) >= 15:
        opts.update(proxy=None, ping_interval=None)
    try:
        ws = connect(
            uri,
            compression=None,
            open_timeout=timeout,
            close_timeout=min(timeout, 2),
            **opts,
        )
        # GeneratorExit is normal when a caller stops early. The WebSocket's
        # default __exit__ would send a 1011 server-error status in this case.
        with closing(ws):
            yield from _receive(
                ws, freq_khz, int(low), int(high), name, password, duration, timeout
            )
    except TimeoutError as exc:
        raise KiwiError("timeout connecting or waiting for KiwiSDR audio") from exc
    except (OSError, WebSocketException) as exc:
        raise KiwiError(
            f"KiwiSDR connection failed or closed ({type(exc).__name__})"
        ) from exc
