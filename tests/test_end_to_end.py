"""Smoke test: features -> four experts -> voting, on tiny synthetic data (CPU, ~1-2 min)."""

import os

import cv2
import pytest

pytest.importorskip("keras")

from expertvote import CLASS_NAMES  # noqa: E402
from expertvote.config import AugmentConfig, DeepConfig  # noqa: E402
from expertvote.data import Sample, write_index  # noqa: E402
from expertvote.experiment import run_voting, train_expert  # noqa: E402
from expertvote.preprocessing import to_uint8  # noqa: E402
from expertvote.store import FeatureCache, build_cache  # noqa: E402

from .test_units import synthetic_mri  # noqa: E402


@pytest.fixture(scope="module")
def cache_dir(tmp_path_factory):
    root = tmp_path_factory.mktemp("images")
    samples = []
    for i in range(30):
        label = i % 3
        s = Sample(str(i), f"{CLASS_NAMES[label]}/{i}.png", label)
        os.makedirs(root / CLASS_NAMES[label], exist_ok=True)
        cv2.imwrite(str(root / s.image), to_uint8(synthetic_mri(256, i, label)))
        samples.append(s)
    write_index(samples, str(root / "index.csv"))
    out = tmp_path_factory.mktemp("features")
    build_cache(str(root), str(out), workers=2)
    return str(out)


def test_split(cache_dir):
    c = FeatureCache(cache_dir)
    assert len(c.train_idx) == 21 and len(c.test_idx) == 9
    assert not set(c.train_idx) & set(c.test_idx)


def test_experts_and_voting(cache_dir, tmp_path):
    cache, out = FeatureCache(cache_dir), str(tmp_path)
    cfg = DeepConfig(epochs=1, batch_size=8, augment=AugmentConfig(factor=2))
    for name in ("knn", "svm", "cnn", "resnet50"):
        r = train_expert(name, cache, out, cfg=cfg, weights="none", verbose=0)
        assert 0.0 <= r["accuracy"] <= 1.0
    summary = run_voting(cache, out, max_weight=2)
    assert set(summary["scenarios"]) == {"I_equal", "II_incremental", "III_resnet_x2"}
    assert os.path.exists(os.path.join(out, "voting", "confusion_III_resnet_x2.png"))
