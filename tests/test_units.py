import pickle

import numpy as np
import pytest

from expertvote.classical import SVM_KERNELS, build_knn, build_svm
from expertvote.config import SCENARIOS, HOGConfig, SVMConfig
from expertvote.features import Representations, hog_features
from expertvote.voting import WeightedVoting, grid_search


def synthetic_mri(size=512, seed=0, label=0):
    """Dark background, skull ring, brain and a bright 'tumor' whose place depends on label."""
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[:size, :size]
    r = np.hypot(yy - size / 2, xx - size / 2)
    img = np.zeros((size, size))
    img[r < 0.45 * size] = 900
    img[r < 0.40 * size] = 450
    cy, cx = [(0.35, 0.35), (0.35, 0.65), (0.62, 0.5)][label]
    rad = [0.10, 0.07, 0.05][label]
    img[np.hypot(yy - cy * size, xx - cx * size) < rad * size] = 1200
    img += rng.normal(0, 25, img.shape)
    return img.astype(np.int16)


def test_hog_dimension():
    f = hog_features(synthetic_mri(), HOGConfig())
    # 128 px, 8 px cells -> 16 cells, 2x2 blocks -> 15 x 15 blocks x 4 cells x 9 bins
    assert f.shape == (15 * 15 * 4 * 9,)


def test_representations():
    rep = Representations()(synthetic_mri())
    assert rep["gray"].shape == rep["edges"].shape == (256, 256)
    assert set(np.unique(rep["edges"])) <= {0, 255}


def test_weighted_voting_equation():
    probs = {"resnet50": np.array([[0.6, 0.4, 0.0]]), "cnn": np.array([[0.0, 1.0, 0.0]]),
             "svm": np.array([[0.0, 1.0, 0.0]]), "knn": np.array([[1.0, 0.0, 0.0]])}
    # equal weights: class 1 gets 0.4 + 1 + 1 = 2.4 > class 0 1.6
    assert WeightedVoting.from_tuple((1, 1, 1, 1)).predict(probs)[0] == 1
    # ResNet50 x4, KNN x3: class 0 = 2.4 + 3 = 5.4 > class 1 = 1.6 + 1 + 1 = 3.6
    assert WeightedVoting.from_tuple((4, 1, 1, 3)).predict(probs)[0] == 0
    p = WeightedVoting.from_tuple((2, 1, 1, 1)).predict_proba(probs)
    np.testing.assert_allclose(p.sum(1), 1.0)


def test_scenarios_and_grid_search():
    assert SCENARIOS["III_resnet_x2"] == (2, 1, 1, 1)
    rng = np.random.default_rng(0)
    y = rng.integers(0, 3, 50)
    good = np.eye(3)[y]
    noisy = rng.dirichlet(np.ones(3), 50)
    probs = {"resnet50": good, "cnn": noisy, "svm": noisy, "knn": noisy}
    best_w, best_acc = grid_search(probs, y, range(3))[0]
    assert best_acc == 1.0 and best_w[0] > 0


@pytest.mark.parametrize("kernel", SVM_KERNELS)
def test_svm_kernels_fit_and_pickle(kernel):
    rng = np.random.default_rng(0)
    x = np.abs(rng.normal(size=(60, 20))).astype(np.float32)
    y = np.repeat([0, 1, 2], 20)
    x[y == 1] += 1.0
    x[y == 2] += 2.0
    model = build_svm(SVMConfig(kernel=kernel, gamma=0.05)).fit(x, y)
    assert model.predict_proba(x).shape == (60, 3)
    pickle.loads(pickle.dumps(model))


def test_knn():
    x = np.array([[0.0], [0.1], [0.2], [5.0], [5.1], [5.2]])
    y = np.array([0, 0, 0, 1, 1, 1])
    knn = build_knn().fit(x, y)
    assert knn.n_neighbors == 3 and knn.predict([[4.9]])[0] == 1
