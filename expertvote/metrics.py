"""Accuracy, precision, recall, F1 (Sec. 4.2) and confusion-matrix figures."""

from typing import Dict, Sequence

import numpy as np
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

from . import CLASS_NAMES


def evaluate(y_true: np.ndarray, y_pred: np.ndarray) -> Dict:
    labels = list(range(len(CLASS_NAMES)))
    cm = confusion_matrix(y_true, y_pred, labels=labels)
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "n_test": int(len(y_true)),
        "confusion_matrix": cm.tolist(),
        "report": classification_report(y_true, y_pred, labels=labels,
                                        target_names=list(CLASS_NAMES),
                                        output_dict=True, zero_division=0),
    }


def format_report(result: Dict, title: str = "") -> str:
    """Text version of Tables 2-5."""
    rep = result["report"]
    lines = [title] if title else []
    lines.append(f"{'Class':<12}{'Precision':>10}{'Recall':>10}{'F1-Score':>10}{'Support':>10}")
    for name in CLASS_NAMES:
        r = rep[name]
        lines.append(f"{name.capitalize():<12}{r['precision']:>10.2f}{r['recall']:>10.2f}"
                     f"{r['f1-score']:>10.2f}{int(r['support']):>10d}")
    lines.append(f"{'Accuracy':<12}{result['accuracy'] * 100:>29.2f}%")
    return "\n".join(lines)


def plot_confusion_matrix(cm: Sequence[Sequence[int]], path: str, title: str = "") -> None:
    """Confusion matrix in the style of Figs. 6-8 (labels 0, 1, 2)."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import seaborn as sns

    fig, ax = plt.subplots(figsize=(5, 4))
    sns.heatmap(np.asarray(cm), annot=True, fmt="d", cmap="Blues", ax=ax)
    ax.set_xlabel("Predicted Labels")
    ax.set_ylabel("True Labels")
    if title:
        ax.set_title(title)
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)
