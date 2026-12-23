"""Direct weight edits for the 2x high-speed branch of the streaming receiver.

Run this file to replay the development comparison. No external data is used.
"""


def edit_fast(weights, gain=0.80, bias=-0.50):
    """Attenuate three long-window inputs and shorten marginal key-down events.

    Layout of key0w is (time, input feature, output channel). Preserve the
    instantaneous and 3-frame inputs. The longer averages can bridge short
    gaps at high mark rates. Keep the original arrays intact for A/B runs.
    """
    w = weights["key0w"].copy()
    w[:, 2:5, :] *= gain
    return {**weights, "key0w": w, "key4b": weights["key4b"] + bias}


def weight_flags(parser):
    group = parser.add_mutually_exclusive_group()
    group.add_argument(
        "--baseline", action="store_true", help="Always use original weights"
    )
    group.add_argument(
        "--force-edit",
        action="store_true",
        help="Use edited weights even for isolated high-speed signals",
    )


def main():
    import os

    for env in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[env] = "1"
    from check_deps import require

    require("numpy", "scipy", models=True)
    from airtest import mixture
    from capacity import RATE, measure, score
    from stream import StreamDecoder

    candidates = [
        (1, 0),
        (1, -1.75),
        (0.80, -0.50),
        (0.75, 0),
        (0.70, 0.40),
        (0.65, 0.80),
        (0.85, -0.75),
        (1, -1.0),
    ]
    print("WPM  chars  edits ordered by (gain, bias)", candidates)
    for speed in [80, 90, 100, 110]:
        totals = [0] * len(candidates)
        chars = 0
        for n, seed, snr in [(10, 773, 12), (38, 89, 12), (40, 42, 12), (26, 562, 5)]:
            pcm, labels = mixture(n, 11, RATE, speed=speed, snr=snr, seed=seed)
            chars += sum(len(s["text"]) for s in labels)
            for j, (gain, bias) in enumerate(candidates):
                d = StreamDecoder(RATE, channels=48, force_edit=True)
                d.fast_weights = edit_fast(d.weights, gain, bias)
                rows, _ = measure(pcm, d, 1.0)
                totals[j] += score(labels, rows)["edits"]
        print(speed, chars, totals, flush=True)


if __name__ == "__main__":
    main()
