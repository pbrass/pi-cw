# Evaluation and training notes

## What the scores mean

Each test passes only mono samples to the decoder. It estimates pitch and tempo without receiving any metadata, station ID, audio filename or text. A clip is exact if the entire normalized string matches. Character error rate (CER) sums insertions, deletions and substitutions and divides by the total reference character count. Spaces and punctuation count. The scorer uppercases, collapses whitespace and normalizes identical procedural signs. The stored spelling of a multi-character prosign such as `<SK>` counts as multiple characters. Scores measure agreement with the published labels, which may themselves contain errors.

### Recordings

| Set | Entire clips correct | Character edits / total | CER |
|---|---:|---:|---:|
| All verified clips in the official test split | 4,253 / 5,556 | 3,236 / 38,237 | 8.46% |
| Extra high-speed holdout, estimated 60–78.3 WPM | 255 / 313 | 133 / 3,120 | 4.26% |
| Guard and original holdout combined | 145 / 172 | 100 / 1,075 | 9.30% |
| Development subset of validation | 3,612 / 4,626 | 2,035 / 29,227 | 6.96% |
| W1AW practice MP3s at 5–40 WPM | 11 / 11 | 0 / 14,495 | 0% |
| Short RufzXP and DK5KE practice checks | 8 / 8 | 0 / 175 | 0% |

The [cw-morse1 dataset](https://huggingface.co/datasets/parsimo2010/cw-morse1) provides 59 source recordings and 135,441 accepted excerpts at the checked revision. Its 124,515 accepted training clips include 538 labeled at 50 WPM or faster. The publisher describes a mix of signal processing and reader agreement. The references have not all been verified by human listeners.

The official test has three source recordings with no source ID in the training pool. Only one official test clip is labeled at 50 WPM or faster. For the extra test, both training pipelines excluded the full capture `HDSDR_20261207_002831Z_7040kHz_RF.wav`. We then took every verified clip labeled at least 60 WPM from that capture's upstream training partition. The 313 excerpts come from 28 receiver windows, total 545.59 seconds and have median estimated speed 64.9 WPM. They are correlated and may overlap. A later, disjoint portion of that same capture occurs in development validation. The high-speed sample has relatively strong signals. Speed alone cannot explain the difference in CER. These clips give little evidence about other operators, long conversations or hand keying at extreme speeds.

The [ARRL files](https://www.arrl.org/code-practice-files) are from March 3–4, 2026. The scorer maps control bytes 0x89, 0x83 and 0x82 to the audible forms =, & and +, removes 0x1A, and ignores an unkeyed trailing less-than sign. This normalization was checked against the recordings during development. The files contain 134 minutes of clean practice audio including Farnsworth spacing. The shorter checks consist of the same word at five speeds from [RufzXP](https://www.rufzxp.net/soundsamples.htm) and a single repeated German sentence at three speeds from [DK5KE](https://www.qsl.net/dk5ke/morsen.html). They verify timing and input formats rather than vocabulary diversity.

An additional qualitative check used the 37-minute first track of [QRQ101NET](https://qrqcw.bandcamp.com/album/qrq101net). Two selected excerpts around 79 and 85 WPM matched a separate envelope-based reading. The complete file produced 60 estimated turns using `--follow`. The transcript contained errors, especially near pitch changes. Neither the turns nor those excerpts have complete publisher-supplied truth labels. This recording was used only for development checks and is excluded from the table.

### Synthetic stress tests

Each row below uses fresh random messages. The same messages recur across conditions within each suite for paired comparisons. The generator in `stress.py` is separate from the training generators. Final seeds 731442 and 731443 differ from the development seeds. The simulated radio variant uses 5% timing jitter, amplitude fading between 0.65 and 1, and white noise at +6 dB. SNR here compares nominal key-down carrier power against noise in 2,500 Hz before fading. These tests assume isolated tones and are easier than many off-air cases.

| WPM | Clean exact | Simulated radio exact | Simulated radio CER |
|---:|---:|---:|---:|
| 50 | 100 / 100 | 100 / 100 | 0% |
| 60 | 100 / 100 | 99 / 100 | 0.05% |
| 80 | 100 / 100 | 99 / 100 | 0.11% |
| 100 | 100 / 100 | 92 / 100 | 0.70% |

| Other simulated conditions | Entire clips correct | CER |
|---|---:|---:|
| Clean, 6–45 WPM | 150 / 150 | 0% |
| Farnsworth, 15–28 WPM character speed | 150 / 150 | 0% |
| Irregular timing, fading, drift and +6 dB noise | 136 / 150 | 0.85% |
| White noise at −8 dB, 6–45 WPM | 52 / 150 | 14.16% |

For the next assessment, collect complete, independently transcribed conversations from multiple operators above 60 WPM. Hold out entire sessions. Score transitions, false text during silence, and callsign accuracy separately from isolated-clip CER. A fixed-frequency beacon can check acquisition but cannot establish the ability to copy unknown prose at high speed.

## How it works

1. Estimate the dominant keyed tone and translate it to complex baseband. Extract five amplitude features every 2.5 ms. A dot at 100 WPM lasts 12 ms.
2. A 3,993-parameter temporal convolutional network predicts key state. Clean up short excursions and interpolate the transitions.
3. A 14,901-parameter temporal convolutional network classifies dot versus dash and the following gap as internal, letter or word. Revisit fast signals at a longer timescale and check the consistency of durations. When phase is stable, a coherent detector can supply alternate boundaries.
4. Convert the classified events to International Morse text using an explicit table. A separate optional pitch tracker splits successive turns before decoding.

The first network sampled a pool of 36,161 real audio clips (about 24 hours, eight shards) plus 4,000 simulated four-second baseband sequences. The second sampled timing annotations from 109,286 verified clips, 1,548,238 marks from 33 sources, plus 40,000 simulated sequences. The real pools overlap. Their counts should not be added. Random minibatches sample with replacement. The generator includes fast 100+ WPM timing and irregular spacing. Both networks trained for 3,000 optimizer steps each on CPU. The two NPZ files contain plain floating-point arrays. No PyTorch runtime is required for inference.

## Reproduction

The original run used Python 3.12, NumPy 2.3.5, SciPy 1.17.0, PyTorch 2.9.1 CPU, PyArrow 25.0.1 and RapidFuzz 4.0.1. Retraining can vary across hardware or library versions. The scripts expect curl, plus FFmpeg for MP3 checks. Run from the package directory in an activated virtual environment. The fetcher verifies SHA-256 before accepting files. Data downloads are only needed for retraining or repeating external benchmarks.

```sh
python -m pip install -r training-requirements.txt
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python benchmark.py synthetic qrq --out simulated.json
python fetch.py test fast valid other arrl speedcheck
python benchmark.py fast test other valid qrq synthetic arrl speedcheck --out repeat.json
```

Compare `repeat.json` to `scores.json`. The published scores were reproduced twice with the bundled weights. Use `--details local-results` to save per-clip predictions and reference labels locally. For training, use a separate working copy of the folder if you plan to replace weights. The commands below write new weights into `retrained/` and keep the originals intact.

```sh
python fetch.py train index
python prepare.py
python train_key.py --out retrained
python train_time.py --out retrained
```

The training download is about 1.51 GB and the feature cache uses about 414 MB. Reserve roughly 4 GB for all data and generated features. To run a retrained decoder, copy both new NPZ files next to `decode.py` in a separate copy. The training logs and `acoustic.json` record the original run. Keep the same held-out capture and partition filters for any comparisons.

## Data provenance

The [dataset revision](https://huggingface.co/datasets/parsimo2010/cw-morse1/tree/74b21bb270716bbc78659eb51fa16f8641a1962c) and [source register](https://huggingface.co/datasets/parsimo2010/cw-morse1/blob/74b21bb270716bbc78659eb51fa16f8641a1962c/LICENSE.md) describe mixed terms. The training rows carry parsimo2010's owner authorization for CW receiver training and evaluation. This is not a blanket open-source license for the recordings. The test set includes [Sam Rose, KC2LRC, 20M CW Wideband I/Q Recording](https://doi.org/10.5281/zenodo.858422), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/), channelized, filtered, shifted, resampled and cropped by the dataset publisher, plus [Buss1000, Lots of Morse Code](https://freesound.org/people/Buss1000/sounds/204968/), CC0. Consult the register for further source credits and terms. The archive includes no third-party recordings or bulk transcripts. The demonstration audio is synthetic.
