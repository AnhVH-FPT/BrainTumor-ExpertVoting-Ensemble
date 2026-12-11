"""Classify MRI slices with the four trained experts and weighted voting.

    python scripts/predict.py slice1.png slice2.png --weights 2 1 1 1

Accepts PNG / JPG images or Figshare ``.mat`` files.
"""

import argparse
import json
import os
import sys
from pathlib import Path

import cv2
import joblib
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from expertvote import CLASS_NAMES, MODEL_NAMES  # noqa: E402
from expertvote.config import HOGConfig, PreprocessConfig  # noqa: E402
from expertvote.data import read_mat  # noqa: E402
from expertvote.deep import load_model, predict_proba  # noqa: E402
from expertvote.features import Representations  # noqa: E402
from expertvote.voting import WeightedVoting  # noqa: E402


def load(path):
    if path.lower().endswith(".mat"):
        return read_mat(path)[0]
    img = cv2.imread(path, cv2.IMREAD_UNCHANGED)
    if img is None:
        raise FileNotFoundError(path)
    return img


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("images", nargs="+")
    ap.add_argument("--output", default="outputs", help="folder with the trained experts")
    ap.add_argument("--features", default="data/features",
                    help="feature folder (to reuse its HOG / edge settings)")
    ap.add_argument("--weights", type=float, nargs=4, default=(2, 1, 1, 1),
                    metavar=("W_RESNET", "W_CNN", "W_SVM", "W_KNN"))
    args = ap.parse_args()

    edge_cfg, hog_cfg = PreprocessConfig(), HOGConfig()
    meta_path = os.path.join(args.features, "meta.json")
    if os.path.exists(meta_path):
        with open(meta_path) as f:
            meta = json.load(f)
        edge_cfg = PreprocessConfig(**meta["edge_config"])
        hog_cfg = HOGConfig(**meta["hog_config"])
    reps = [Representations(edge_cfg, hog_cfg)(load(p)) for p in args.images]
    gray = np.stack([r["gray"] for r in reps])
    edges = np.stack([r["edges"] for r in reps])
    hog = np.stack([r["hog"] for r in reps])

    out = Path(args.output)
    probs = {
        "resnet50": predict_proba(load_model(str(out / "resnet50" / "model.keras")), edges),
        "cnn": predict_proba(load_model(str(out / "cnn" / "model.keras")), gray),
        "svm": joblib.load(out / "svm" / "model.joblib").predict_proba(hog),
        "knn": joblib.load(out / "knn" / "model.joblib").predict_proba(hog),
    }
    voter = WeightedVoting.from_tuple(args.weights)
    final, conf = voter.predict(probs), voter.predict_proba(probs)
    for i, path in enumerate(args.images):
        votes = ", ".join(f"{m}={CLASS_NAMES[int(probs[m][i].argmax())]}" for m in MODEL_NAMES)
        print(f"{path}: {CLASS_NAMES[final[i]]} ({conf[i, final[i]]:.2f})  [{votes}]")


if __name__ == "__main__":
    main()
