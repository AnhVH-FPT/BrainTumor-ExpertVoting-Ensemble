"""Weighted voting of the experts (Sec. 3.3, Eq. 1).

    y_final = argmax_c  sum_i  w_i * p_{i,c}

where p_{i,c} is the confidence of classifier i for class c and w_i its weight.
"""

import itertools
from typing import Dict, Iterable, List, Sequence, Tuple

import numpy as np

from . import MODEL_NAMES


class WeightedVoting:
    def __init__(self, weights: Dict[str, float]):
        self.weights = dict(weights)

    @classmethod
    def from_tuple(cls, weights: Sequence[float], names: Sequence[str] = MODEL_NAMES):
        return cls(dict(zip(names, weights)))

    def scores(self, probs: Dict[str, np.ndarray]) -> np.ndarray:
        """Weighted sum of class confidences, ``(N, C)``."""
        total = None
        for name, w in self.weights.items():
            if w == 0:
                continue
            p = np.asarray(probs[name], dtype=np.float64)
            total = w * p if total is None else total + w * p
        if total is None:
            raise ValueError("all weights are zero")
        return total

    def predict(self, probs: Dict[str, np.ndarray]) -> np.ndarray:
        return self.scores(probs).argmax(1)

    def predict_proba(self, probs: Dict[str, np.ndarray]) -> np.ndarray:
        s = self.scores(probs)
        return s / s.sum(1, keepdims=True)


def grid_search(probs: Dict[str, np.ndarray], y_true: np.ndarray,
                values: Iterable[int] = (0, 1, 2, 3, 4),
                names: Sequence[str] = MODEL_NAMES) -> List[Tuple[Tuple[int, ...], float]]:
    """Accuracy of every integer weight combination, best first.

    Note: selecting weights on the test set (as an analysis tool) is optimistic;
    use ``probs`` of a validation split to choose weights for deployment.
    """
    values = list(values)
    results = []
    for w in itertools.product(values, repeat=len(names)):
        if not any(w):
            continue
        pred = WeightedVoting.from_tuple(w, names).predict(probs)
        results.append((tuple(w), float((pred == y_true).mean())))
    results.sort(key=lambda r: (-r[1], sum(r[0])))
    return results
