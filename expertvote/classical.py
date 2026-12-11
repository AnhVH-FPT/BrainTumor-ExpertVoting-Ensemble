"""HOG-KNN and HOG-SVM experts (Sec. 3.2.1 and 3.2.4).

The SVM was tried with seven kernels: Linear, RBF, Polynomial, Sigmoid,
Chi-Square, Laplacian and Gaussian; the Linear kernel was retained.
"""

from functools import partial
from typing import Optional

import numpy as np
from sklearn.metrics.pairwise import chi2_kernel, laplacian_kernel
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from .config import KNNConfig, SVMConfig

SVM_KERNELS = ("linear", "rbf", "poly", "sigmoid", "chi2", "laplacian", "gaussian")


def build_knn(cfg: Optional[KNNConfig] = None) -> KNeighborsClassifier:
    """k = 3 nearest neighbours with the L2 (Euclidean) distance."""
    cfg = cfg or KNNConfig()
    return KNeighborsClassifier(n_neighbors=cfg.n_neighbors, metric=cfg.metric, n_jobs=-1)


def _callable_kernel(name: str, gamma: float):
    if name == "chi2":
        # HOG features are non-negative, so the exponential chi-square kernel applies.
        # functools.partial keeps the fitted model picklable (joblib).
        return partial(chi2_kernel, gamma=gamma)
    if name == "laplacian":
        return partial(laplacian_kernel, gamma=gamma)
    raise ValueError(name)


def build_svm(cfg: Optional[SVMConfig] = None, seed: int = 0):
    """SVM on HOG features; ``probability=True`` gives the confidences used for voting."""
    cfg = cfg or SVMConfig()
    k = cfg.kernel.lower()
    common = dict(C=cfg.C, probability=True, random_state=seed)
    if k == "linear":
        return SVC(kernel="linear", **common)
    if k in ("rbf", "gaussian"):
        # The Gaussian kernel is the RBF kernel exp(-gamma ||x - y||^2); "rbf" uses
        # scikit-learn's automatic gamma ('scale'), "gaussian" the fixed cfg.gamma.
        return SVC(kernel="rbf", gamma="scale" if k == "rbf" else cfg.gamma, **common)
    if k == "poly":
        return make_pipeline(StandardScaler(),
                             SVC(kernel="poly", degree=cfg.degree, gamma="scale", **common))
    if k == "sigmoid":
        return make_pipeline(StandardScaler(), SVC(kernel="sigmoid", gamma="scale", **common))
    if k in ("chi2", "laplacian"):
        return SVC(kernel=_callable_kernel(k, cfg.gamma), **common)
    raise ValueError(f"unknown kernel {cfg.kernel!r}; choose from {SVM_KERNELS}")


def predict_proba(model, x: np.ndarray) -> np.ndarray:
    return model.predict_proba(x).astype(np.float32)

