"""Train one or more experts on the shared 70/30 split.

    python scripts/train.py --model knn
    python scripts/train.py --model svm --kernel linear
    python scripts/train.py --model cnn
    python scripts/train.py --model resnet50
    python scripts/train.py --model all

Each expert saves its model, metrics, confusion matrix and its test-set
confidences (``<output>/probs/<model>.npy``) used by ``vote.py``.
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from expertvote import MODEL_NAMES  # noqa: E402
from expertvote.classical import SVM_KERNELS  # noqa: E402
from expertvote.config import AugmentConfig, KNNConfig, SVMConfig, cnn_config, resnet_config  # noqa: E402
from expertvote.experiment import train_expert  # noqa: E402
from expertvote.store import FeatureCache  # noqa: E402


def add_args(ap):
    ap.add_argument("--features", default="data/features")
    ap.add_argument("--output", default="outputs")
    ap.add_argument("--k", type=int, default=KNNConfig().n_neighbors, help="KNN neighbours")
    ap.add_argument("--kernel", default=SVMConfig().kernel, choices=SVM_KERNELS)
    ap.add_argument("--C", type=float, default=SVMConfig().C)
    ap.add_argument("--epochs", type=int, default=None, help="override (default 60)")
    ap.add_argument("--batch-size", type=int, default=None, help="override (default 32)")
    ap.add_argument("--lr", type=float, default=None,
                    help="override (default 1e-3 CNN-MRI, 1e-4 ResNet50)")
    ap.add_argument("--aug-factor", type=int, default=None,
                    help="override (default 1 CNN-MRI, 6 ResNet50)")
    ap.add_argument("--weights", default="imagenet", help="ResNet50 initial weights or 'none'")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--verbose", type=int, default=1)


def run(models, args):
    cache = FeatureCache(args.features)
    results = {}
    for m in models:
        print(f"\n===== {m} =====")
        cfg = None
        if m in ("cnn", "resnet50"):
            cfg = resnet_config() if m == "resnet50" else cnn_config()
            cfg.seed = args.seed
            if args.epochs is not None:
                cfg.epochs = args.epochs
            if args.batch_size is not None:
                cfg.batch_size = args.batch_size
            if args.lr is not None:
                cfg.learning_rate = args.lr
            if args.aug_factor is not None:
                cfg.augment = AugmentConfig(factor=args.aug_factor)
        results[m] = train_expert(m, cache, args.output,
                                  knn_cfg=KNNConfig(n_neighbors=args.k),
                                  svm_cfg=SVMConfig(kernel=args.kernel, C=args.C),
                                  seed=args.seed, cfg=cfg, weights=args.weights,
                                  verbose=args.verbose)
    return results


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True, choices=list(MODEL_NAMES) + ["all"])
    add_args(ap)
    args = ap.parse_args()
    run(MODEL_NAMES if args.model == "all" else [args.model], args)


if __name__ == "__main__":
    main()
