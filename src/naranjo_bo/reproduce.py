"""Rebuild every result that can be computed from the deposited files (no API calls).

    python -m naranjo_bo.reproduce            # writes results/original, results/revision, results/figures

1. results/original  - values reported in the originally submitted manuscript, recomputed and checked
                       (expert labels as recorded).
2. results/revision  - analyses added in the revision (expert-label corrections applied).
3. results/robustness - classification metrics under class imbalance (majority-class baseline, balanced accuracy,
                       macro-F1, kappa, bootstrap CIs), inference on the temperature effect (CIs, paired tests, GEE),
                       fold-specific CV weights, and quality control of every model-output file.
4. results/figures   - Online Resource Figure S9.
"""
import argparse
import os

from . import figures, original, revision, robustness


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", default="results")
    a = ap.parse_args(argv)
    original.main(["--out", os.path.join(a.out, "original")])
    revision.main(["--out", os.path.join(a.out, "revision")])
    robustness.main(["--out", os.path.join(a.out, "robustness")])
    figures.main(["--revision", os.path.join(a.out, "revision"), "--out", os.path.join(a.out, "figures")])
    print(f"\nAll outputs written to {a.out}/")


if __name__ == "__main__":
    main()
