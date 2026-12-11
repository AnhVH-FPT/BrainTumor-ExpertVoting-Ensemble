"""Feature cache: all representations of the dataset, plus the shared 70 / 30 split.

``data/features/`` holds

    gray.npy    (N, 256, 256) uint8   grayscale slices       -> CNN-MRI
    edges.npy   (N, 256, 256) uint8   Canny edge images      -> ResNet50
    hog.npy     (N, D)        float32 HOG descriptors        -> SVM, KNN
    labels.npy  (N,)          int     0 glioma, 1 meningioma, 2 pituitary
    meta.json                 ids, patient ids, configs
    split.json                train / test ids (one split shared by all experts)
"""

import os
import time
from concurrent.futures import ProcessPoolExecutor
from typing import Dict, Optional, Tuple

import cv2
import numpy as np
from sklearn.model_selection import train_test_split

from .config import SPLIT_SEED, TEST_SIZE, HOGConfig, PreprocessConfig
from .data import read_index
from .features import Representations
from .utils import load_json, save_json


def _compute(job):
    path, edge_cfg, hog_cfg = job
    image = cv2.imread(path, cv2.IMREAD_UNCHANGED)
    if image is None:
        raise FileNotFoundError(path)
    t0 = time.perf_counter()
    rep = Representations(edge_cfg, hog_cfg)(image)
    return rep, time.perf_counter() - t0


def build_cache(images_root: str, out_dir: str, edge_cfg: Optional[PreprocessConfig] = None,
                hog_cfg: Optional[HOGConfig] = None, workers: Optional[int] = None,
                test_size: float = TEST_SIZE, seed: int = SPLIT_SEED) -> None:
    edge_cfg, hog_cfg = edge_cfg or PreprocessConfig(), hog_cfg or HOGConfig()
    samples = read_index(os.path.join(images_root, "index.csv"))
    n, size = len(samples), edge_cfg.image_size
    gray = np.empty((n, size, size), np.uint8)
    edges = np.empty((n, size, size), np.uint8)
    hogs, times = [], []
    jobs = [(os.path.join(images_root, s.image), edge_cfg, hog_cfg) for s in samples]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for i, (rep, dt) in enumerate(pool.map(_compute, jobs, chunksize=16)):
            gray[i], edges[i] = rep["gray"], rep["edges"]
            hogs.append(rep["hog"])
            times.append(dt)
            if (i + 1) % 500 == 0 or i + 1 == n:
                print(f"  {i + 1}/{n}")

    os.makedirs(out_dir, exist_ok=True)
    np.save(os.path.join(out_dir, "gray.npy"), gray)
    np.save(os.path.join(out_dir, "edges.npy"), edges)
    np.save(os.path.join(out_dir, "hog.npy"), np.stack(hogs))
    labels = np.array([s.label for s in samples])
    np.save(os.path.join(out_dir, "labels.npy"), labels)
    save_json({"ids": [s.id for s in samples], "pids": [s.pid for s in samples],
               "edge_config": edge_cfg.to_dict(), "hog_config": hog_cfg.to_dict(),
               "hog_dim": int(len(hogs[0])),
               "mean_seconds_per_image": float(np.mean(times))},
              os.path.join(out_dir, "meta.json"))
    make_split(out_dir, test_size, seed)


def make_split(cache_dir: str, test_size: float = TEST_SIZE, seed: int = SPLIT_SEED) -> None:
    """Stratified random 70 / 30 split (Sec. 4.1), saved as ids."""
    ids = load_json(os.path.join(cache_dir, "meta.json"))["ids"]
    labels = np.load(os.path.join(cache_dir, "labels.npy"))
    tr, te = train_test_split(np.arange(len(ids)), test_size=test_size,
                              random_state=seed, stratify=labels)
    save_json({"seed": seed, "test_size": test_size,
               "train": [ids[i] for i in sorted(tr)], "test": [ids[i] for i in sorted(te)]},
              os.path.join(cache_dir, "split.json"))


class FeatureCache:
    def __init__(self, cache_dir: str):
        self.dir = cache_dir
        self.meta = load_json(os.path.join(cache_dir, "meta.json"))
        self.labels = np.load(os.path.join(cache_dir, "labels.npy"))
        split = load_json(os.path.join(cache_dir, "split.json"))
        pos = {sid: i for i, sid in enumerate(self.meta["ids"])}
        self.train_idx = np.array([pos[i] for i in split["train"]])
        self.test_idx = np.array([pos[i] for i in split["test"]])
        self._arrays: Dict[str, np.ndarray] = {}

    def array(self, name: str) -> np.ndarray:
        if name not in self._arrays:
            self._arrays[name] = np.load(os.path.join(self.dir, f"{name}.npy"), mmap_mode="r")
        return self._arrays[name]

    def train_test(self, name: str) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        a = self.array(name)
        return (np.asarray(a[self.train_idx]), self.labels[self.train_idx],
                np.asarray(a[self.test_idx]), self.labels[self.test_idx])

    @property
    def test_ids(self):
        return [self.meta["ids"][i] for i in self.test_idx]
