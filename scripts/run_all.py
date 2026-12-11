"""Full experiment: train the four experts, then evaluate the voting scenarios.

    python scripts/run_all.py --features data/features --output outputs
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from expertvote import MODEL_NAMES  # noqa: E402
from expertvote.experiment import run_voting  # noqa: E402
from expertvote.store import FeatureCache  # noqa: E402

from train import add_args, run  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    add_args(ap)
    args = ap.parse_args()
    run(MODEL_NAMES, args)
    print("\n===== Voting system =====")
    run_voting(FeatureCache(args.features), args.output)


if __name__ == "__main__":
    main()
