# pi-cw

Copy several Morse transmissions from one KiwiSDR receiver slot. The receiver listens to one USB passband, tracks individual audio tones, and appends decoded text to each track about once per second. It also accepts PCM WAV files.

The target is a **Raspberry Pi Zero 2 W running 64-bit Linux**. Inference runs on the CPU with two small convolutional networks, 18,894 parameters in total. The trained weights are in this repository. No GPU, online model service or training install is needed.

[Benchmark results and limits](BENCHMARKS.md) · [Single-signal recordings](OFFLINE.md) · [Training, sources and evaluation](EVALUATION.md)

## Start on the Pi

Use Python 3.11 or newer with an account that can clone this private repository. The commands below assume Raspberry Pi OS Lite (64-bit), Git and the Python venv package.

```sh
git clone https://github.com/pbrass/pi-cw.git
cd pi-cw
python3 -m venv .venv
. .venv/bin/activate
python -m pip install --only-binary=:all: -r requirements.txt
python live.py wav demo.wav
```

The demo switches from a 655 Hz station sending `CQ CQ DE W4ABC K` to an 850 Hz reply of `W4ABC DE K7XYZ 5NN 73`. Add `--realtime` to pace replay or `--json` for machine-readable updates. WAV replay accepts 16-bit mono or stereo PCM at 6–96 kHz. For a single dominant station in a longer audio file, including compressed formats through FFmpeg, try `python decode.py --follow recording.mp3`.

## Listen to a KiwiSDR

Choose an available receiver from the [KiwiSDR directory](https://kiwisdr.com/public/) that allows external clients. Respect the operator's terms and time limits. Replace `HOST` with the receiver hostname. Adjust the port, TLS setting and dial frequency to suit that receiver.

```sh
python live.py kiwi HOST --port 8073 --freq 7020 --channels 4 --duration 60
python live.py kiwi HOST --port 443 --tls --freq 7020 --channels 8 --duration 60 --json
```

- `--freq` is the lower USB dial in kHz. The default 100–4,900 Hz audio passband at 7020 kHz covers approximately 7020.1–7024.9 kHz. A 700 Hz tone appears at 7020.7 kHz.
- `--channels` limits active decoder tracks within that single connection. Start at four and benchmark the Pi before increasing it. Leave a slot or two for stations that change frequency. The software default is 12 slots.
- `--separation` sets the minimum spacing for discovery, initially 100 Hz. To monitor selected tones, use e.g. `--tones 650 1400`. A nearby spectral peak must be present. `--wpm` supplies a common character-speed hint for ambiguous short messages.
- Use `KIWI_PASSWORD` only with `--tls` for a password-protected receiver. The client checks TLS certificates. It releases the connection on exit, reports busy or denied sessions, and never retries automatically. Omitting `--duration` keeps listening until interrupted or disconnected.
- The six-second rolling window is updated every second. By default it holds back 1.5 seconds of audio to settle symbol boundaries. Typical output delay is 1.5–2.5 seconds plus processing and network buffering. For very slow sending, try `--history 12 --lag 3`.

Text goes to standard output. Status, discontinuities and slow-update warnings go to standard error. With `--json`, concatenate each record's `text` by `track` **without stripping leading spaces**. Times are seconds of received audio. `start` and `end` bound the characters and `at` gives the update time. `hz` is audio pitch. `rf_khz` is present when a dial is known. A missing packet starts fresh tracks and discards undecided text. Track IDs follow tones. A single operator can appear under several IDs.

## Measure simultaneous capacity

```sh
python capacity.py --counts 1 2 4 6 8 12 16 --speeds 60 100 --seconds 30 --seeds 2401 6759 --json results/pi.json
python capacity.py --counts 4 8 12 --speeds 100 --variant mixed --seconds 120 --json results/mixed.json
```

The benchmark generates one mixed audio signal per case and withholds the station count, pitches, messages and speeds from the decoder. It reports the largest tested count where **every station has at most 5% character error**, all stations are found, no extra text-bearing tracks appear and all full updates meet their deadlines on every seed. Check `WORST` and `MISSED` before trusting an average. The test excludes network latency and uses a fixed 48-slot ceiling. Synthesis can use more memory than the live decoder. Use shorter runs on a memory-constrained board.

`live.py`, `capacity.py` and `overlays.py` select edited weights for fast, closely spaced signals. Use `--baseline` to compare the original weights, or `--force-edit` for the experimental edit on all fast signals. Both networks on disk stay unchanged. [How the edit was tested](BENCHMARKS.md#programming-the-weights).

## Integrate

```python
from contextlib import closing
from kiwi import blocks
from stream import StreamDecoder

decoder = None
with closing(blocks("HOST", freq_khz=7020, duration=60)) as audio:
    for rate, pcm, gap in audio:
        if decoder is None:
            decoder = StreamDecoder(rate, channels=4)
        for row in decoder.feed(pcm, discontinuity=gap):
            print(row)
if decoder is not None:
    for row in decoder.finish():
        print(row)
```

The command-line programs limit numerical libraries to one thread. If embedding on the Pi, set `OPENBLAS_NUM_THREADS=1` and `OMP_NUM_THREADS=1` before importing NumPy. The WebSocket receiver and the decoder operate locally. No recordings or transcripts are uploaded.

## Limits and tests

The decoder assumes keyed International Morse on distinct tones. Overlapping frequencies, fading, a much stronger neighbor, clicky keying, long Farnsworth gaps, pitch changes and very short replies can cause missed, split or false text. An unknown group appears as `�`. There is no dictionary completing callsigns. A full track table can miss the start of a new station.

```sh
python -m unittest discover -v
```

The test suite runs offline. It includes a local WebSocket receiver, packet loss, WAV replay, irregular packet sizes, silence, fade recovery, speed changes and direct model-edit checks. Training and the optional recorded-audio benchmarks belong on a larger machine.
