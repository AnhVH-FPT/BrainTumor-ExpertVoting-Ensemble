"""The three data representations of Section 3.1.

* HOG features          -> SVM and KNN experts      (Sec. 3.1.1)
* Canny edge images     -> ResNet50 expert          (Sec. 3.1.2)
* Grayscale MRI images  -> CNN-MRI expert           (Sec. 3.1.3)
"""

from typing import Optional

import cv2
import numpy as np

from .config import HOGConfig, PreprocessConfig
from .preprocessing import EdgePipeline, to_grayscale


def grayscale_image(image: np.ndarray, size: int = 256) -> np.ndarray:
    """Original slice as a ``size x size`` uint8 grayscale image (Sec. 3.1.3)."""
    gray = to_grayscale(image)
    if gray.shape != (size, size):
        gray = cv2.resize(gray, (size, size), interpolation=cv2.INTER_AREA)
    return gray


def hog_features(image: np.ndarray, cfg: Optional[HOGConfig] = None) -> np.ndarray:
    """Histogram of Oriented Gradients of the grayscale slice (Sec. 3.1.1)."""
    from skimage.feature import hog

    cfg = cfg or HOGConfig()
    gray = grayscale_image(image, cfg.image_size)
    return hog(gray, orientations=cfg.orientations,
               pixels_per_cell=tuple(cfg.pixels_per_cell),
               cells_per_block=tuple(cfg.cells_per_block),
               block_norm=cfg.block_norm, feature_vector=True).astype(np.float32)


class Representations:
    """Compute all three representations of one MRI slice."""

    def __init__(self, edge_cfg: Optional[PreprocessConfig] = None,
                 hog_cfg: Optional[HOGConfig] = None, gray_size: int = 256):
        self.edge_pipeline = EdgePipeline(edge_cfg or PreprocessConfig())
        self.hog_cfg = hog_cfg or HOGConfig()
        self.gray_size = gray_size

    def __call__(self, image: np.ndarray):
        return {
            "gray": grayscale_image(image, self.gray_size),
            "edges": self.edge_pipeline(image),
            "hog": hog_features(image, self.hog_cfg),
        }
