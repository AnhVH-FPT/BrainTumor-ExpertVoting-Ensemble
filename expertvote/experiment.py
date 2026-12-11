"""Training of the four experts and evaluation of the voting system.

Each trained expert writes its test-set confidences to
``<output>/probs/<model>.npy``; the voting step only needs these files.
"""

import os
import time
from typing import Dict, Optional, Sequence

import numpy as np

from . import CLASS_NAMES, MODEL_NAMES
from .config import SCENARIOS, DeepConfig, KNNConfig, SVMConfig, cnn_config, resnet_config
from .metrics import evaluate, format_report, plot_confusion_matrix
from .store import FeatureCache
from .utils import save_json, set_seed
from .voting import WeightedVoting, grid_search

# representation used by each expert
REPRESENTATION = {"resnet50": "edges", "cnn": "gray", "svm": "hog", "knn": "hog"}
TITLES = {"resnet50": "ResNet50 (edge images)", "cnn": "CNN-MRI (grayscale images)",
          "svm": "SVM (HOG features)", "knn": "KNN (HOG features)"}


def _finish(name: str, prob: np.ndarray, y: np.ndarray, out: str, extra: Dict) -> Dict:
    os.makedirs(os.path.join(out, "probs"), exist_ok=True)
    np.save(os.path.join(out, "probs", f"{name}.npy"), prob)
    result = evaluate(y, prob.argmax(1))
    result.update(extra)
    model_dir = os.path.join(out, name)
    save_json(result, os.path.join(model_dir, "metrics.json"))
    text = format_report(result, TITLES[name])
    with open(os.path.join(model_dir, "classification_report.txt"), "w") as f:
        f.write(text + "\n")
    plot_confusion_matrix(result["confusion_matrix"],
                          os.path.join(model_dir, "confusion_matrix.png"), TITLES[name])
    print(text)
    return result


def train_classical(name: str, cache: FeatureCache, out: str,
                    knn_cfg: Optional[KNNConfig] = None,
                    svm_cfg: Optional[SVMConfig] = None, seed: int = 42) -> Dict:
    import joblib

    from .classical import build_knn, build_svm

    xtr, ytr, xte, yte = cache.train_test("hog")
    model = build_knn(knn_cfg) if name == "knn" else build_svm(svm_cfg, seed)
    t0 = time.time()
    model.fit(xtr, ytr)
    fit_s = time.time() - t0
    t0 = time.perf_counter()
    prob = model.predict_proba(xte).astype(np.float32)
    pred_s = (time.perf_counter() - t0) / len(xte)
    os.makedirs(os.path.join(out, name), exist_ok=True)
    joblib.dump(model, os.path.join(out, name, "model.joblib"))
    cfg = (knn_cfg or KNNConfig()) if name == "knn" else (svm_cfg or SVMConfig())
    return _finish(name, prob, yte, out, {"fit_seconds": fit_s, "seconds_per_image": pred_s,
                                          "config": vars(cfg)})


def train_deep_expert(name: str, cache: FeatureCache, out: str,
                      cfg: Optional[DeepConfig] = None, weights: str = "imagenet",
                      verbose: int = 1) -> Dict:
    import cv2

    from .deep import build_cnn_mri, build_resnet50, predict_proba, train_deep

    cfg = cfg or (resnet_config() if name == "resnet50" else cnn_config())
    set_seed(cfg.seed)
    xtr, ytr, xte, yte = cache.train_test(REPRESENTATION[name])
    if name == "resnet50":
        model = build_resnet50(len(CLASS_NAMES), cfg.image_size, weights)
        interp = cv2.INTER_NEAREST      # keep edge maps binary
    else:
        model = build_cnn_mri(len(CLASS_NAMES), cfg.image_size)
        interp = cv2.INTER_LINEAR
    model_dir = os.path.join(out, name)
    os.makedirs(model_dir, exist_ok=True)
    t0 = time.time()
    hist = train_deep(model, xtr, ytr, cfg, os.path.join(model_dir, "history.csv"),
                      verbose, interp)
    fit_s = time.time() - t0
    model.save(os.path.join(model_dir, "model.keras"))
    t0 = time.perf_counter()
    prob = predict_proba(model, xte, cfg.batch_size)
    pred_s = (time.perf_counter() - t0) / len(xte)
    return _finish(name, prob, yte, out, {
        "fit_seconds": fit_s, "seconds_per_image": pred_s, "config": cfg.to_dict(),
        "history": {k: [float(v) for v in vals] for k, vals in hist.history.items()}})


def train_expert(name: str, cache: FeatureCache, out: str, **kwargs) -> Dict:
    if name in ("knn", "svm"):
        return train_classical(name, cache, out, **{k: v for k, v in kwargs.items()
                                                     if k in ("knn_cfg", "svm_cfg", "seed")})
    return train_deep_expert(name, cache, out, **{k: v for k, v in kwargs.items()
                                                  if k in ("cfg", "weights", "verbose")})


def load_probs(out: str, names: Sequence[str] = MODEL_NAMES) -> Dict[str, np.ndarray]:
    return {n: np.load(os.path.join(out, "probs", f"{n}.npy")) for n in names}


def run_voting(cache: FeatureCache, out: str, scenarios: Optional[Dict] = None,
               search: bool = True, max_weight: int = 4) -> Dict:
    """Evaluate the voting scenarios of Sec. 4.5 (and optionally a weight grid search)."""
    scenarios = scenarios or SCENARIOS
    y = cache.labels[cache.test_idx]
    probs = load_probs(out)
    vote_dir = os.path.join(out, "voting")
    os.makedirs(vote_dir, exist_ok=True)

    summary = {"individual": {n: float((p.argmax(1) == y).mean()) for n, p in probs.items()},
               "scenarios": {}}
    for name, w in scenarios.items():
        voter = WeightedVoting.from_tuple(w)
        result = evaluate(y, voter.predict(probs))
        result["weights"] = dict(zip(MODEL_NAMES, w))
        summary["scenarios"][name] = result
        title = f"Scenario {name} - weights " + ", ".join(
            f"{m}={v}" for m, v in zip(MODEL_NAMES, w))
        plot_confusion_matrix(result["confusion_matrix"],
                              os.path.join(vote_dir, f"confusion_{name}.png"), title)
        print(format_report(result, title) + "\n")

    if search:
        grid = grid_search(probs, y, range(max_weight + 1))
        summary["grid_search_top10"] = [{"weights": dict(zip(MODEL_NAMES, w)), "accuracy": a}
                                        for w, a in grid[:10]]
    save_json(summary, os.path.join(vote_dir, "voting_results.json"))

    lines = [f"{'Model / scenario':<34}{'Accuracy (%)':>14}"]
    for n, a in summary["individual"].items():
        lines.append(f"{TITLES[n]:<34}{a * 100:>14.2f}")
    for n, r in summary["scenarios"].items():
        w = ",".join(f"{v:g}" for v in r["weights"].values())
        lines.append(f"{'Voting ' + n + ' (' + w + ')':<34}{r['accuracy'] * 100:>14.2f}")
    if search:
        best = summary["grid_search_top10"][0]
        lines.append(f"{'Best grid weights ' + str(tuple(best['weights'].values())):<34}"
                     f"{best['accuracy'] * 100:>14.2f}")
    table = "\n".join(lines)
    with open(os.path.join(vote_dir, "summary.txt"), "w") as f:
        f.write(table + "\n")
    print(table)
    return summary
