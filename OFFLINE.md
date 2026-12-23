# Morse decoder

A local decoder for International Morse audio. It estimates the pitch and sending speed from a recording, detects key presses with a convolutional network, and uses a second network to interpret timing. It does not use an English dictionary or autocomplete callsigns. Both trained models are included.

## Try the two-operator demo

Run these commands from the checkout. On Linux, the [quick start](README.md#quick-start-on-linux) sets up the same environment. If you use uv, the first command handles Python dependencies automatically.

```sh
uv run decode.py --follow demo.wav
```

With Python 3.11 or newer and pip, use the following commands on macOS or Linux.

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python decode.py --follow demo.wav
python -m unittest -v
```

The simulated exchange has a 60 WPM sender at 655 Hz and an 85 WPM reply at 850 Hz. Expect two timestamped rows containing `CQ CQ DE W4ABC K` and `W4ABC DE K7XYZ 5NN 73`. The identifiers are example text. The audio was synthesized locally with noise.

## Decode your own recordings

```sh
python decode.py capture.wav
python decode.py --follow conversation.mp3
python decode.py --json --hz 650 --wpm 65 short.wav
python decode.py --follow --json net.mp3 > turns.json
```

- PCM WAV input needs NumPy and SciPy. Other formats, including MP3, M4A, OGG and FLAC, require the `ffmpeg` executable on PATH. The reader mixes stereo to mono and resamples to 8 kHz. Give it demodulated audio. A raw I/Q recording needs demodulation first.
- Default mode follows one dominant tone in the recording. Automatic search covers roughly 120–3,400 Hz. Use `--hz` for a specific **audio** pitch. A 7.0475 MHz transmission might produce a 700 Hz tone in the recording.
- `--follow` estimates changes in the dominant pitch and decodes successive turns separately. Use it for two operators taking turns or longer nets. Timestamps are seconds from the start. It can miss short transmissions, split a fading signal, or join operators on the same pitch. It cannot cleanly separate simultaneous stations.
- `--wpm` supplies a character speed hint. It helps on short or ambiguous clips. Three equal marks with equal gaps could be S or TTT depending on tempo. The reported WPM measures character timing. With Farnsworth spacing, the overall message can be much slower.
- `--json` includes text, Morse groups, estimated WPM, tone and mark count. Unknown patterns become `�` and the original dots and dashes remain in the Morse field. A slash between groups separates words. The slash character itself is `-..-.`.
- Supports A–Z, digits, common punctuation and selected procedural signs. Identical codes share a printable representation, including BT as `=`, AR as `+`, AS as `&`, and KN as `(`. Non-Latin alphabets, American landline Morse and speech are outside this model's scope.
- The file is processed offline in memory. No training data, GPU, model server or network connection is needed once the Python dependencies are installed. Weak or unrelated audio can still yield plausible-looking nonsense.

For Python use, start in this directory.

```python
from decode import decode
from radio import audio
from follow import follow

samples = audio("demo.wav")
for turn in follow(samples, decode):
    print(turn["start"], turn["wpm"], turn["text"])
```

## Results

See [EVALUATION.md](EVALUATION.md) for the split, test conditions, external sources and reproduction commands. The high-speed off-air check copied 255 of 313 short clips exactly. Across those clips the character error rate was 4.26%. They all come from a single 40-meter capture, so that result gives limited evidence about new operators. The full public test split yielded 8.46% character error.

## Where to listen

- [Northern Utah WebSDR](https://www.sdrutah.org/) offers receivers covering 40 and 20 meters. Receiver 4 uses an east-pointing antenna. Use CW mode and tune to one distinct signal.
- [QRQ Crew](https://www.qrqcrew.club/) holds a high-speed CW activity night on Tuesdays from 2300 to 0300 UTC. Listen for CQ QC. Speed varies.
- For scheduled traffic, try [W1AW](https://www.arrl.org/w1aw-operating-schedule) at 7047.5 or 14047.5 kHz. For callsigns with known times, [the international beacon schedule](https://www.ncdxf.org/beacon/beaconschedule.html) includes 14100 kHz. A scheduled transmitter is not proof of reception.
- [KiwiSDR's Python client](https://github.com/jks-prv/kiwiclient) includes a recorder for receivers that allow it. Save audio as WAV, then run this decoder on the file. Follow each receiver operator's usage limits.
- [QRQ101NET](https://qrqcw.bandcamp.com/album/qrq101net) offers long archived high-speed conversations. Use `--follow` to try them. The recordings have no complete reference text here.
