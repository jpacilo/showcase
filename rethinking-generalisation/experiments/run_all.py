"""Run every MiniGoogLeNet experiment the page reports. Resumable: finished runs are skipped.

    python -m experiments.run_all            # all runs, in priority order
    python -m experiments.run_all --only true random_labels
    python -m experiments.run_all --quick    # 2 epochs on everything, to smoke-test the pipeline

About 5.5 hours on an Apple M3 Pro (MPS); results land in results/runs/*.json.
"""

import argparse
import sys

from rethink.train import RESULTS, Config, run

RUNS = [
    # Figure 1a: randomised labels and inputs, no regularisation.
    Config("true", tags=["fig1a", "corruption"]),
    Config("random_labels", corruption=1.0, tags=["fig1a", "corruption"]),
    Config("shuffled_pixels", inputs="shuffled", tags=["fig1a"]),
    Config("random_pixels", inputs="random", tags=["fig1a"]),
    Config("gaussian", inputs="gaussian", tags=["fig1a"]),
    # Figures 1b and 1c: partially corrupted labels.
    Config("corrupt_0.2", corruption=0.2, tags=["corruption"]),
    Config("corrupt_0.4", corruption=0.4, tags=["corruption"]),
    Config("corrupt_0.6", corruption=0.6, tags=["corruption"]),
    Config("corrupt_0.8", corruption=0.8, tags=["corruption"]),
    # Table 1: explicit regularisers on true labels (capped, since they need not reach 100%).
    Config("wd", weight_decay=5e-4, max_epochs=40, tags=["regularisers"]),
    Config("crop", random_crop=True, max_epochs=40, tags=["regularisers"]),
    # Appendix E: explicit regularisation does not stop it fitting random labels.
    Config("random_labels_wd", corruption=1.0, weight_decay=5e-4, tags=["regularisers"]),
]


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", nargs="*")
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args(argv)
    for cfg in RUNS:
        if args.only and cfg.name not in args.only:
            continue
        if args.quick:
            cfg.name, cfg.max_epochs = f"quick_{cfg.name}", 2
        if (RESULTS / f"{cfg.name}.json").exists() and not args.force:
            print(f"skip {cfg.name} (done)")
            continue
        run(cfg)


if __name__ == "__main__":
    sys.exit(main())
