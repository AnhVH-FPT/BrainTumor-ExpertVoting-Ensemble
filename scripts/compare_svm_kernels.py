"""Compare the seven SVM kernels on HOG features (Sec. 3.2.4).

    python scripts/compare_svm_kernels.py --features data/features

Kernels: linear, rbf, poly, sigmoid, chi2, laplacian, gaussian.
Results go to ``<output>/svm_kernels.csv``.
"""

import argparse
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from expertvote.classical import SVM_KERNELS, build_svm  # noqa: E402
from expertvote.config import SVMConfig  # noqa: E402
from expertvote.store import FeatureCache  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--features", default="data/features")
    ap.add_argument("--output", default="outputs")
    ap.add_argument("--kernels", nargs="+", default=list(SVM_KERNELS), choices=SVM_KERNELS)
    ap.add_argument("--C", type=float, default=1.0)
    ap.add_argument("--gamma", type=float, default=SVMConfig().gamma)
    args = ap.parse_args()

    xtr, ytr, xte, yte = FeatureCache(args.features).train_test("hog")
    rows = ["kernel,accuracy,fit_seconds"]
    for k in args.kernels:
        model = build_svm(SVMConfig(kernel=k, C=args.C, gamma=args.gamma))
        t0 = time.time()
        model.fit(xtr, ytr)
        dt = time.time() - t0
        acc = float((model.predict(xte) == yte).mean())
        rows.append(f"{k},{acc:.4f},{dt:.1f}")
        print(f"{k:<10} accuracy={acc * 100:6.2f}%  ({dt:.1f} s)")
    os.makedirs(args.output, exist_ok=True)
    with open(os.path.join(args.output, "svm_kernels.csv"), "w") as f:
        f.write("\n".join(rows) + "\n")


if __name__ == "__main__":
    main()
