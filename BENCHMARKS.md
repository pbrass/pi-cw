# Streaming measurements

The strongest result is on generated, closely spaced 100 WPM signals. In a two-minute test with 38 simultaneous stations, the weight edit reduced character errors from **736 to 265 out of 32,409 characters**. The improvement on recorded CW is much less certain. All throughput measurements below come from an x86-64 host. The physical Pi Zero 2 W has yet to be measured.

[All synthetic runs](benchmarks/synthetic.csv) · [All recorded-audio mixtures](benchmarks/recordings.csv) · [Offline model and data provenance](EVALUATION.md)

## How many stations?

Each 30-second run combined equally spaced independent transmissions between 300 and 4,600 Hz in one 12 kHz mono stream. Interference, timing jitter, drift, fading and the common noise floor were present at the receiver input. Nominal carrier power was 12 dB above the noise in 2,500 Hz. Two fresh seeds, 2401 and 6759, were used per count. The mixed test independently chooses a speed from 60 to 100 WPM per station. The speed column in the mixed CSV rows gives the upper limit.

| Sending speed | Largest count passing with original weights | Largest count passing with automatic selection | Aggregate CER at automatic limit | Worst station across both runs |
|---|---:|---:|---:|---:|
| 60 WPM | 42 | 42 | 0.78% | 3.33% |
| 60–100 WPM mixed | 38 | 38 | 0.30% | 3.85% |
| 100 WPM | 36 | 39 | 1.21% | 4.95% |

The count passes only if every station has at most 5% character error, there are no missing or extra text-bearing tracks, and every full processing update meets its deadline in **both** runs. This is the largest observed passing count in a small sweep. At 100 WPM and 40 stations, one seed passed and two stations failed on the other seed. At 44 stations, nominal spacing is exactly 100 Hz. Small frequency offsets and drift can push neighboring signals inside the discovery limit and split tracks repeatedly.

| Paired test at 100 WPM | Reference characters | Original errors | Automatic errors | Original CER | Automatic CER |
|---|---:|---:|---:|---:|---:|
| 36 stations, two 30 s runs | 14,798 | 205 | 43 | 1.39% | 0.29% |
| 38 stations, two 30 s runs | 15,621 | 370 | 105 | 2.37% | 0.67% |
| 39 stations, two 30 s runs | 16,038 | 504 | 194 | 3.14% | 1.21% |
| 40 stations, two 30 s runs | 16,443 | 742 | 345 | 4.51% | 2.10% |
| 38 stations, separate 120 s run | 32,409 | 736 | 265 | 2.27% | 0.82% |

For a weaker +6 dB mixture of 38 stations at 100 WPM, the number of stations within the 5% limit rose from 5 to 37. The worst station still had 5.94% error. The largest tested count passing at that noise level was 24 for both models.

## Programming the weights

A 100 WPM dot lasts about 12 ms. Interference can fill in the short gaps. The high-speed branch estimates carrier phase, projects the complex signal onto that phase and upsamples by two. It retains the same original score correction in both comparisons.

[The edit](key_edit.py) operates on copies of two tensors at load time. It scales the 240 first-layer connections from the 7- and 13-frame coherent averages and the 9-frame magnitude average by 0.8. It leaves the instantaneous and 3-frame features alone. It also subtracts 0.5 from the final key-down bias. There is no added inference pass or gradient training. Both NPZ files are unchanged.

The initial search varied output bias and first-layer gains. The replay script compares eight shortlisted pairs using synthetic development seeds 42, 89, 562 and 773, separate from the final sweep. Applying the edit indiscriminately hurt artificially accelerated radio excerpts. The default uses it only above an estimated 73 WPM with another tracked tone within 200 Hz, the half-bandwidth of the 400 Hz complex channelizer. Changes to that choice invalidate cached high-speed scores. Use `--baseline` for the original model and `--force-edit` to remove the spacing condition. The latter is experimental.

[The separate timing experiment](time_edit.py) changes three connections to the dot/dash and gap outputs. In isolated-clip replay it reduced errors on its development set from 2,368 to 2,309 out of 19,480 characters. It also reduced errors on the official test split from 5,263 to 5,243 out of 38,237. But it raised errors on the fast holdout from 192 to 194 and on the other holdouts from 174 to 180. **The timing edit is disabled in the receiver.** This diagnostic uses the streaming symbol decoder on individual clips. The single-file results in EVALUATION.md use a separate decoder with additional full-recording processing.

## Recorded CW and live reception

One 30-second KiwiSDR reception at a 7020 kHz USB dial delivered 359,970 samples at 11,999 Hz over 704 packets without a sequence gap. Replay produced one text-bearing track near 7021.937 kHz at approximately 26 WPM. There was no reference transcript or known count of active senders. This verifies the input path only. The repo contains no off-air audio or transcripts.

The labeled radio experiment uses [cw-morse1](https://huggingface.co/datasets/parsimo2010/cw-morse1) excerpts with estimated character speeds of 60–78.3 WPM. The source pool contains 313 short clips from a single capture excluded from both original training pipelines. The experiment shifts separate sequences of these clips into the same passband, equalizes clip RMS and inserts 0.6 s gaps. Each mixture uses distinct clip IDs, though original audio can overlap. The resulting simultaneity is artificial. Several runs reuse clips and clips in a single track can come from different operators.

| Stations | Duration | Seed | Stations at or below 5% CER | Aggregate CER |
|---|---:|---:|---:|---:|
| 16 | 30 s | 42 | 9 / 16 | 4.73% |
| 16 | 30 s | 3312 | 13 / 16 | 3.54% |
| 16 | 30 s | 83478 | 12 / 16 | 4.61% |
| 28 | 18 s | 17299 | 12 / 28 | 6.73% |
| 32 | 14 s | 83591 | 5 / 32 | 8.35% |
| 38 | 14 s | 83591 | 1 / 38 | 13.50% |
| 40 | 14 s | 83591 | 1 / 40 | 15.62% |

The two weight settings gave identical results at natural speed on these mixes. Seeds 42 and 3312 informed the fade handling and routing decision, so treat them as development cases. The other mixtures test new arrangements of the same source pool. The small number of recordings and changing clip selections limit comparisons across counts.

For an additional stress test, `--accelerate` plays the same baseband sequences at 1.5× speed before placing them at their target frequencies. It also changes the noise bandwidth and keying envelope. At 16 stations on seed 42, forcing the edit raised CER from 6.57% to 8.69%. Automatic selection preserved 6.57%. At 28 stations automatic selection raised CER from 13.19% to 15.31%. At 38 stations it lowered CER from 41.73% to 35.84%, still very poor. Real 100 WPM exchanges with independent transcripts remain a priority for validation.

## Scoring and compute

The receiver gets only PCM with a 48-track ceiling, 100 Hz minimum separation, 1 s updates, 1.5 s lag and six seconds of rolling history. The scorer matches one emitted track to one reference station by median frequency within 25 Hz. It never matches by decoded content. Character error rate counts insertions, deletions and substitutions, including spaces. Extra tracks incur the full length of their text. Splitting a track therefore costs both omitted text and extra output, and aggregate CER can exceed 100%.

The host ran Linux x86-64 on an AMD EPYC 9V74 with Python 3.12.16, NumPy 2.3.5 and SciPy 1.17.0. Each synthetic job used one pinned logical CPU and single-threaded numerical libraries. Separate sweeps ran concurrently. For 38 stations at 100 WPM over 120 seconds, the automatic decoder used 0.129 CPU seconds per input second, with a 232 ms 95th-percentile update and no missed deadlines. The process peaked near 155 MiB including test-signal generation. It would be misleading to convert host throughput into a Pi station count.

Timing includes feeding and flushing, excludes synthesis, model loading, scoring and network transport, and carries processing backlog forward. Final flush has no deadline. Peak RSS includes earlier cases and synthesis. The Parquet overlay tool has substantially higher RAM needs than live listening.

I also ran the CPU code under 64-bit ARM user-mode emulation with a Cortex-A53 CPU model, Debian arm64 Python 3.13, NumPy 2.2.4 and SciPy 1.15.3. All 39 tests run there passed. At the time of these benchmarks the native suite passed 44 tests, including five CLI subprocess tests. Emulation checks compatibility only. Use the [on-board benchmark](README.md#measure-simultaneous-capacity) to measure real-time capacity on a Pi.

## Reproduce

Run from the repository root after installing the runtime dependencies. Repeat a command with `--baseline` for the paired comparison. Use `--json results/name.json` to save individual station metrics. The main sweep and the supplemental 37- and 43-station cases below are combined in the CSV. Timing and RSS vary by run.

```sh
python key_edit.py
python capacity.py --counts 4 12 24 32 36 37 38 39 40 41 42 43 44 --speeds 60 100 --seconds 30 --seeds 2401 6759
python capacity.py --counts 4 12 24 32 36 37 38 39 40 41 42 43 44 --variant mixed --speeds 100 --seconds 30 --seeds 2401 6759
python capacity.py --counts 38 --speeds 100 --seconds 120 --seeds 240303
python capacity.py --counts 12 24 32 38 --speeds 80 100 --snr 6 --seconds 30 --seeds 23109
```

For the recording checks on a workstation, install the two extra scoring packages and use the pinned data fetcher. See [source terms](EVALUATION.md#data-provenance) before downloading. For a paired overlay, add `--baseline`. For accelerated variants, add `--accelerate`, optionally with `--force-edit`. The nominal duration is specified before speedup.

```sh
python -m pip install 'pyarrow>=18' 'rapidfuzz>=3.10'
python fetch.py fast
python overlays.py --counts 4 8 12 16 --seed 42 --seconds 30
python overlays.py --counts 16 --seed 3312 --seconds 30
python overlays.py --counts 16 --seed 83478 --seconds 30
python overlays.py --counts 28 --seed 17299 --seconds 18
python overlays.py --counts 32 38 40 --seed 83591 --seconds 14
python fetch.py valid test other
python time_edit.py --sets valid test fast other
```
