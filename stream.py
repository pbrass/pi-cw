"""Separate concurrent CW carriers and commit timed text in bounded memory."""

from dataclasses import dataclass

import numpy as np
from scipy import fft, signal
from scipy.ndimage import uniform_filter1d

from decode import TEXT, classify, events, models, regularity
from key_edit import edit_fast
from radio import FPS, KEY_DIL, features, infer


@dataclass
class Track:
    uid: int
    hz: float
    born: float
    seen: float
    last: float = -1.0
    space: bool = False
    wpm: float = 0.0
    strength: float = 0.0
    cache: np.ndarray | None = None
    cache_at: float = 0.0
    factor: int = 1
    use_edit: bool = False


def find_tones(x, rate, low, high, separation, limit, tracked=()):
    """Estimate carriers independently of decoder hints. Suppress keying sidebands."""
    n = int(round(rate * 0.25))
    if len(x) < n or not np.any(x):
        return []
    frames = np.lib.stride_tricks.sliding_window_view(x, n)[:: n // 2]
    size = fft.next_fast_len(2 * n)
    step = rate / size
    mag = abs(fft.rfft(frames * np.hanning(n).astype("f"), size, axis=1))
    power = np.mean(mag**2, axis=0)
    a = max(1, round(low / step))
    b = min(len(power) - 1, round(high / step) + 1)
    if b <= a:
        raise ValueError("Passband must span at least one FFT bin")
    peak = np.max(power[a:b])
    floor = max(np.median(power[a:b]), peak * 1.0e-4, 1.0e-17)
    # A strong out-of-band signal must not suppress a nearby in-band peak.
    search = power.copy()
    search[:a] = search[b:] = 0
    peaks = signal.find_peaks(
        search,
        distance=max(1, int(separation / step)),
        height=max(peak * 0.006, floor * 7),
    )[0]
    peaks = peaks[(peaks >= a) & (peaks < b)]
    candidates = []
    for i in peaks[np.argsort(-power[peaks])]:
        side = max(4, round(46 / step))
        near = power[max(a, i - side) : min(b, i + side)]
        # Hysteresis is local to an existing, keyed carrier. A short fade
        # should not force a new track ID or erase the timing history.
        known = any(abs(i * step - hz) <= 8 for hz in tracked)
        cutoff = max(peak * 0.012, floor * 13)
        if not known and power[i] < cutoff:
            continue
        if power[i] < (3 if known else 6) * np.median(near):
            continue
        y = np.log(power[i - 1 : i + 2].clip(1.0e-20))
        k = 0.5 * (y[0] - y[2]) / min(-1.0e-7, y[0] + y[2] - 2 * y[1])
        hz = float((i + k) * step)
        if not low <= hz <= high:
            continue
        candidates.append((hz, float(10 * np.log10(power[i] / floor))))
        if len(candidates) >= limit:
            break
    return candidates


def split_band(x, rate, pitches):
    """Decimating complex filters at each carrier, producing 400 samples/s.

    The input tap matrix is shared across channels. Select sample centers from
    absolute fractional hops so receivers at e.g. 20,250 Hz don't drift.
    """
    h = round(0.007 * rate)
    offsets = np.arange(-h, h + 1)
    win = np.hanning(2 * h + 1).astype("f")
    win /= win.sum()
    centers = np.rint(np.arange(round(len(x) * FPS / rate)) * rate / FPS).astype(int)
    frames = np.lib.stride_tricks.sliding_window_view(np.pad(x, (h, h)), 2 * h + 1)[
        centers
    ]
    hz = np.asarray(pitches)
    phase = -2j * np.pi / rate * hz
    taps = np.exp(offsets[:, None] * phase).astype("complex64")
    taps *= win[:, None]
    # One real-valued matrix multiplication for the whole filter bank.
    out = frames @ taps.view("f")
    base = out.view("complex64") * np.exp(centers[:, None] * phase).astype("complex64")
    return np.ascontiguousarray(base.T)


def _scores(z, weights, ref, fast):
    if fast:
        # Recover carrier phase across weak dots, then upsample the envelope to
        # give the key-state CNN the same time resolution as a slower sender.
        carrier = uniform_filter1d(z, 33)
        phase = np.maximum(
            0.0, (z * carrier.conj()).real / np.maximum(1.0e-9, abs(carrier))
        )
        z = signal.resample_poly(phase.astype("complex64"), 2, 1)
    scores = infer(features(z), weights, "key", KEY_DIL)[:, 0]
    if fast:
        scores -= 0.28
    # Do not amplify the noise floor in a long inter-word pause.
    weak = np.abs(z) < ref * 0.23
    scores[weak] = np.minimum(scores[weak], -1.0)
    return scores


def _update_key(t, z, now, weights, ref, factor):
    # Re-evaluate the previous 200 ms at each edge and leave a further
    # 100 ms for centered convolutions. Reuse earlier scores, never old text.
    advance = round((now - t.cache_at) * FPS)
    keep = len(z) - advance - 80
    if (
        t.cache is None
        or factor != t.factor
        or keep < 1
        or len(t.cache) < (keep + 80) * factor
    ):
        scores = _scores(z, weights, ref, factor == 2)
    else:
        start = max(0, keep - 40)
        new = _scores(z[start:], weights, ref, factor == 2)
        scores = np.concatenate(
            [
                t.cache[-(keep + 80) * factor : -80 * factor],
                new[(keep - start) * factor :],
            ]
        )
    t.cache = scores
    t.cache_at = now
    t.factor = factor
    return scores


def symbols(t, z, now, weights, hint=None, fast_weights=None):
    """Return (start, stop, character, word boundary) plus estimated WPM."""
    if len(z) < 12 or not np.any(z):
        return [], 0.0
    amp = np.abs(z)
    lo, hi, ref, peak = np.quantile(amp, [0.15, 0.85, 0.90, 0.975])
    # Short replies may occupy less than 15% of the analysis window.
    if hi < 0.4 * peak:
        hi = ref = peak
    if hi <= 0 or lo > hi * 0.66:
        return [], 0.0
    factor = 2 if (hint or t.wpm) > 73 else 1
    for _ in range(2):
        key = fast_weights if factor == 2 and fast_weights is not None else weights
        scores = _update_key(t, z, now, key, ref, factor)
        pairs = events(scores, hint / factor if hint else None) / factor
        if len(pairs) < 2:
            return [], 0.0
        bit, end, wpm = classify(pairs, weights, hint, timed=True)
        if factor == 1 and (hint or wpm) > 73 and len(pairs) >= 4:
            factor = 2
            continue
        break
    # Reject unkeyed interference with irregular excursions between states.
    if not 2.7 <= wpm <= 135 or (
        len(pairs) >= 8 and regularity(pairs, 1.2 / wpm) > 0.35
    ):
        return [], 0.0
    groups = []
    a = 0
    for j in np.flatnonzero(end):
        pattern = "".join("-" if b else "." for b in bit[a : j + 1])
        groups.append(
            (pairs[a, 0], pairs[j, 1], TEXT.get(pattern, "�"), bool(end[j] == 2))
        )
        a = j + 1
    return groups, float(wpm)


class StreamDecoder:
    """One bounded receive buffer and stable track IDs for a single passband.

    feed accepts arbitrary packet sizes. finish flushes outstanding symbols once.
    Output text is append-only per ID, including any leading word separator.
    """

    def __init__(
        self,
        rate=12000,
        *,
        low=100,
        high=None,
        channels=12,
        separation=100,
        pitches=None,
        step=1.0,
        lag=1.5,
        history=6.0,
        wpm=None,
        baseline=False,
        force_edit=False,
    ):
        self.rate = int(rate)
        self.low = float(low)
        self.high = float(high if high is not None else min(4900, rate / 2 - 40))
        self.separation = float(separation)
        self.limit = int(channels)
        self.step = round(step * rate)
        self.lag = lag
        self.size = round(rate * history)
        self.wpm = wpm
        self.pitches = list(pitches or [])
        if (
            not 6000 <= self.rate <= 96000
            or not 0 < self.low < self.high < self.rate / 2
        ):
            raise ValueError("Check receiver sample rate and passband")
        if not 1 <= self.limit <= 64 or not 30 <= self.separation < 5000:
            raise ValueError("Use 1–64 channels and at least 30 Hz separation")
        if (
            not 0.25 <= step <= 3
            or not 0.3 <= lag <= 5
            or not step + lag + 1 <= history <= 20
        ):
            raise ValueError("Require 0.25–3 s steps, 0.3–5 s lag and 1 s left context")
        if wpm is not None and not 3 <= wpm <= 120:
            raise ValueError("WPM outside 3–120")
        if len(self.pitches) > self.limit or any(
            not self.low <= f <= self.high for f in self.pitches
        ):
            raise ValueError("Fixed tones must fit the passband and channel count")
        if len(set(self.pitches)) != len(self.pitches):
            raise ValueError("Duplicate fixed tone")
        self.weights = models()
        if baseline and force_edit:
            raise ValueError("Choose at most one override for high-speed weights")
        self.force_edit = force_edit
        self.fast_weights = None if baseline else edit_fast(self.weights)
        self.samples = 0
        self.count = 0
        self.max_active = 0
        self.ticks = 0
        self.reset()

    def reset(self):
        """Throw away partial characters after a gap. The collection clock continues."""
        self.buffer = np.empty(self.size, dtype="f")
        self.segment_start = self.samples / self.rate
        self.used = 0
        self.pending = 0
        self.tracks = []
        self.done = False
        self.committed = self.samples / self.rate

    def _add(self, hz, born, now, snr):
        self.count += 1
        track = Track(self.count, hz, born, now, strength=snr)
        self.tracks.append(track)
        return track

    def feed(self, block, discontinuity=False):
        if discontinuity:
            self.reset()
        if self.done:
            raise ValueError("Stream closed. Call reset before reuse.")
        block = np.asarray(block, dtype="f")
        if block.ndim != 1 or not np.isfinite(block).all():
            raise ValueError("Expected finite mono PCM")
        rows = []
        while len(block):
            n = min(len(block), self.step - self.pending)
            spill = max(0, self.used + n - self.size)
            if spill:
                self.buffer[: self.used - spill] = self.buffer[spill : self.used]
                self.used -= spill
            self.buffer[self.used : self.used + n] = block[:n]
            self.used += n
            self.samples += n
            self.pending += n
            block = block[n:]
            if self.pending == self.step:
                self.pending = 0
                rows.extend(self._tick(False))
        return rows

    def finish(self):
        if self.done:
            return []
        self.done = True
        return self._tick(True) if self.used else []

    def _track(self, x, now):
        # Reacquire once per update. Matched tracks survive short inter-word gaps.
        duration = min(max(1.5, self.step / self.rate), len(x) / self.rate)
        recent = x[-round(duration * self.rate) :]
        # Pinned tones restrict the search but still require evidence of a
        # carrier. Otherwise normalized noise looks like a rapid keyer.
        tones = find_tones(
            recent,
            self.rate,
            self.low,
            self.high,
            30 if self.pitches else self.separation,
            64 if self.pitches else self.limit,
            tracked=[t.hz for t in self.tracks if t.last >= 0.0],
        )
        lifetime = max(2.5, self.lag + self.step / self.rate)
        # Reconcile a returning carrier before expiring its track. The last
        # spectrum spans more than a second, so an update time alone may
        # overstate the actual length of a gap.
        self.tracks = [
            t
            for t in self.tracks
            if now - t.seen - duration <= lifetime + 1.0e-6
            and (
                now - t.seen <= lifetime + 1.0e-6
                or any(abs(hz - t.hz) < 8 for hz, _ in tones)
            )
        ]
        for hz, snr in tones:
            if self.pitches:
                nearest = min(self.pitches, key=lambda f: abs(f - hz))
                if abs(nearest - hz) > 20:
                    continue
                hz = nearest
            track = min(self.tracks, key=lambda t: abs(t.hz - hz), default=None)
            if track is not None and abs(track.hz - hz) < (
                0.01 if self.pitches else min(32, self.separation * 0.45)
            ):
                if not self.pitches:
                    track.hz = 0.35 * track.hz + 0.65 * hz
                track.seen = now
                track.strength = snr
            elif len(self.tracks) < self.limit:
                self._add(hz, max(self.segment_start, now - duration), now, snr)

    def _tick(self, final):
        self.ticks += 1
        x = self.buffer[: self.used]
        now = self.samples / self.rate
        base = now - self.used / self.rate
        cutoff = now if final else now - self.lag
        if not final or self.pending or not self.tracks:
            self._track(x, now)
        self.max_active = max(self.max_active, len(self.tracks))
        if not self.tracks or cutoff <= self.committed:
            return []
        band = split_band(x, self.rate, [t.hz for t in self.tracks])
        rows = []
        for t, z in zip(self.tracks, band):
            start = max(0, round((t.born - base) * FPS))
            # Only apply the edit to fast signals with a neighbor inside
            # the channelizer's +/-200 Hz baseband. Attenuating broad
            # features can lose weak dots on an isolated station.
            use_edit = self.fast_weights is not None and (
                self.force_edit
                or any(
                    peer is not t and abs(peer.hz - t.hz) < FPS / 2
                    for peer in self.tracks
                )
            )
            if t.use_edit != use_edit:
                t.use_edit = use_edit
                if t.factor == 2:
                    t.cache = None
            chars, wpm = symbols(
                t,
                z[start:],
                now,
                self.weights,
                self.wpm,
                self.fast_weights if use_edit else None,
            )
            if not chars:
                continue
            text = ""
            times = []
            first = None
            for a, b, c, word in chars:
                a += base + start / FPS
                b += base + start / FPS
                if (
                    b <= self.committed - 0.008
                    or b > cutoff
                    or b > t.seen + 0.1
                    or b <= t.last + 0.012
                ):
                    continue
                if t.last >= 0 and (
                    t.space or a - t.last > max(0.9, 6 * 1.2 / max(3, wpm))
                ):
                    text += " "
                if first is None:
                    first = max(a, self.segment_start, t.last + 0.0001)
                text += c
                times.append(float(b))
                t.space = word
                t.last = float(b)
            if text:
                t.wpm = wpm
                rows.append(
                    dict(
                        track=t.uid,
                        hz=round(t.hz, 2),
                        wpm=round(wpm, 1),
                        start=round(first, 4),
                        end=round(times[-1], 4),
                        at=round(now, 4),
                        text=text,
                    )
                )
        self.committed = cutoff
        return rows
