"""Combine the experts with weighted voting (Sec. 3.3, 4.5).

    python scripts/vote.py                                  # scenarios I-III + grid search
    python scripts/vote.py --weights 2 1 1 1                # custom (ResNet50 CNN SVM KNN)

Requires ``<output>/probs/{resnet50,cnn,svm,knn}.npy`` written by train.py.
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from expertvote.config import SCENARIOS  # noqa: E402
from expertvote.experiment import run_voting  # noqa: E402
from expertvote.store import FeatureCache  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--features", default="data/features")
    ap.add_argument("--output", default="outputs")
    ap.add_argument("--weights", type=float, nargs=4, metavar=("W_RESNET", "W_CNN", "W_SVM", "W_KNN"))
    ap.add_argument("--no-search", action="store_true", help="skip the weight grid search")
    ap.add_argument("--max-weight", type=int, default=4)
    args = ap.parse_args()

    scenarios = {"custom": tuple(args.weights)} if args.weights else SCENARIOS
    run_voting(FeatureCache(args.features), args.output, scenarios,
               search=not args.no_search, max_weight=args.max_weight)


if __name__ == "__main__":
    main()
