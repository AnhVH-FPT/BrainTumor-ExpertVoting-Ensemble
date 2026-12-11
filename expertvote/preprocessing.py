"""Canny edge images for the ResNet50 expert (Sec. 3.1.2).

Same pipeline as Vu & Vajda, ICPR 2024 (https://doi.org/10.1007/978-3-031-78201-5_15):

    MRI slice
      -> grayscale (+ resize to 256 x 256)
      -> Gaussian blur (5 x 5)
      -> Balance Contrast Enhancement Technique (BCET), output range [0, 255]
      -> K-means clustering, K = 4 (skull, brain tissue, fluid, tumor)
      -> morphological opening + closing (3 x 3)
      -> Canny edge detector (hysteresis thresholds 100 / 200)
"""

from dataclasses import dataclass
from typing import Optional

import cv2
import numpy as np

from .config import PreprocessConfig


# --------------------------------------------------------------------------- #
# Individual steps
# --------------------------------------------------------------------------- #
def to_uint8(image: np.ndarray) -> np.ndarray:
    """Min-max scale an arbitrary-range image (e.g. int16 MRI) to uint8."""
    image = np.asarray(image)
    if image.dtype == np.uint8:
        return image
    image = image.astype(np.float64)
    lo, hi = float(image.min()), float(image.max())
    if hi <= lo:
        return np.zeros(image.shape, dtype=np.uint8)
    return np.round((image - lo) / (hi - lo) * 255.0).astype(np.uint8)


def to_grayscale(image: np.ndarray) -> np.ndarray:
    """Return a single-channel uint8 image."""
    image = to_uint8(image)
    if image.ndim == 3:
        if image.shape[2] == 4:
            image = cv2.cvtColor(image, cv2.COLOR_BGRA2GRAY)
        elif image.shape[2] == 3:
            image = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        else:
            image = image[..., 0]
    return image


def gaussian_blur(image: np.ndarray, kernel: int = 5) -> np.ndarray:
    """Noise reduction with a ``kernel x kernel`` Gaussian (sigma from kernel size)."""
    return cv2.GaussianBlur(image, (kernel, kernel), 0)


def bcet(image: np.ndarray, low: float = 0.0, high: float = 255.0,
         mean: float = 110.0) -> np.ndarray:
    """Balance Contrast Enhancement Technique (Guo, 1991).

    Fits the parabola ``y = a (x - b)^2 + c`` so that the output image has
    minimum ``low`` (L), maximum ``high`` (H) and mean ``mean`` (E):

        s = mean(x^2)
        b = [h^2 (E - L) - s (H - L) + l^2 (H - E)]
            / (2 [h (E - L) - e (H - L) + l (H - E)])
        a = (H - L) / [(h - l)(h + l - 2 b)]
        c = L - a (l - b)^2

    where l, h, e are the input minimum, maximum and mean. If the parabola is
    not monotonic on [l, h] (``b`` inside the interval) a linear stretch to
    [L, H] is used instead.
    """
    x = image.astype(np.float64)
    l, h = float(x.min()), float(x.max())
    if h <= l:
        return np.full(image.shape, low, dtype=np.uint8)
    e = float(x.mean())
    s = float(np.mean(x ** 2))
    L, H, E = float(low), float(high), float(mean)

    denom = 2.0 * (h * (E - L) - e * (H - L) + l * (H - E))
    use_linear = abs(denom) < 1e-12
    if not use_linear:
        b = (h ** 2 * (E - L) - s * (H - L) + l ** 2 * (H - E)) / denom
        use_linear = l < b < h or abs(h + l - 2.0 * b) < 1e-12
    if use_linear:
        y = (x - l) / (h - l) * (H - L) + L
    else:
        a = (H - L) / ((h - l) * (h + l - 2.0 * b))
        c = L - a * (l - b) ** 2
        y = a * (x - b) ** 2 + c
    return np.clip(np.round(y), L, H).astype(np.uint8)


def kmeans_segment(image: np.ndarray, k: int = 4, attempts: int = 3,
                   seed: int = 0) -> np.ndarray:
    """Intensity K-means; every pixel is replaced by its cluster centre.

    Clusters are relabelled by increasing centre intensity so the output is
    deterministic for a fixed seed.
    """
    samples = image.reshape(-1, 1).astype(np.float32)
    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 100, 0.2)
    cv2.setRNGSeed(seed)
    _, labels, centers = cv2.kmeans(samples, k, None, criteria, attempts,
                                    cv2.KMEANS_PP_CENTERS)
    centers = np.clip(np.round(centers.ravel()), 0, 255).astype(np.uint8)
    segmented = centers[labels.ravel()]
    return segmented.reshape(image.shape)


def morphology(image: np.ndarray, kernel: int = 3) -> np.ndarray:
    """Opening followed by closing with a ``kernel x kernel`` rectangle."""
    se = cv2.getStructuringElement(cv2.MORPH_RECT, (kernel, kernel))
    opened = cv2.morphologyEx(image, cv2.MORPH_OPEN, se)
    return cv2.morphologyEx(opened, cv2.MORPH_CLOSE, se)


def canny(image: np.ndarray, low: int = 100, high: int = 200) -> np.ndarray:
    """Canny edge detector (Sobel gradients, NMS, double threshold, hysteresis)."""
    return cv2.Canny(image, low, high)


# --------------------------------------------------------------------------- #
# Full pipeline
# --------------------------------------------------------------------------- #
@dataclass
class PipelineStages:
    original: np.ndarray
    blurred: np.ndarray
    enhanced: np.ndarray
    segmented: np.ndarray
    morphed: np.ndarray
    edges: np.ndarray


class EdgePipeline:
    """Callable implementing the complete Section 3.1 pipeline."""

    def __init__(self, config: Optional[PreprocessConfig] = None):
        self.cfg = config or PreprocessConfig()

    def stages(self, image: np.ndarray) -> PipelineStages:
        cfg = self.cfg
        gray = to_grayscale(image)
        if cfg.image_size and gray.shape[:2] != (cfg.image_size, cfg.image_size):
            gray = cv2.resize(gray, (cfg.image_size, cfg.image_size),
                              interpolation=cv2.INTER_AREA)
        blurred = gaussian_blur(gray, cfg.blur_kernel)
        enhanced = bcet(blurred, cfg.bcet_low, cfg.bcet_high, cfg.bcet_mean)
        segmented = kmeans_segment(enhanced, cfg.kmeans_clusters,
                                   cfg.kmeans_attempts, cfg.kmeans_seed)
        morphed = morphology(segmented, cfg.morph_kernel)
        edges = canny(morphed, cfg.canny_low, cfg.canny_high)
        return PipelineStages(gray, blurred, enhanced, segmented, morphed, edges)

    def __call__(self, image: np.ndarray) -> np.ndarray:
        """Return the uint8 edge image (0 / 255)."""
        return self.stages(image).edges
