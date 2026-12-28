"""Quality gate: fail the build if the freshly trained model is not good enough.

Reads Results/metrics.json (written by train.py) and exits non-zero when the
test-set R2 is below the minimum, which stops CI before anything is deployed.
"""

import argparse
import json
import os
import sys

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DEFAULT_METRICS_PATH = os.path.join(BASE_DIR, "Results", "metrics.json")
DEFAULT_MIN_R2 = 0.85


def check_metrics(metrics_path, min_r2):
    """Return (passed, r2) for the metrics file at `metrics_path`."""
    with open(metrics_path) as infile:
        metrics = json.load(infile)
    r2 = float(metrics["r2"])
    return r2 >= min_r2, r2


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--metrics", default=DEFAULT_METRICS_PATH)
    parser.add_argument("--min-r2", type=float, default=DEFAULT_MIN_R2)
    args = parser.parse_args(argv)

    try:
        passed, r2 = check_metrics(args.metrics, args.min_r2)
    except FileNotFoundError:
        print(f"ERROR: metrics file not found: {args.metrics} (did train.py run?)")
        return 2

    if passed:
        print(f"PASS: R2 {r2:.3f} >= minimum {args.min_r2:.3f}")
        return 0
    print(f"FAIL: R2 {r2:.3f} is below the minimum {args.min_r2:.3f}")
    return 1


if __name__ == "__main__":
    sys.exit(main())
