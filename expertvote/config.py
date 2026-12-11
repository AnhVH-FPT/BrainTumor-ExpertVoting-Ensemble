"""Default hyper-parameters (Section 3 and 4 of the paper)."""

from dataclasses import asdict, dataclass, field
from typing import Tuple


@dataclass
class PreprocessConfig:
    """Canny edge pipeline of Vu & Vajda (ICPR 2024), used for the ResNet50 expert."""

    image_size: int = 256
    blur_kernel: int = 5
    bcet_low: float = 0.0
    bcet_high: float = 255.0
    bcet_mean: float = 110.0
    kmeans_clusters: int = 4
    kmeans_attempts: int = 3
    kmeans_seed: int = 0
    morph_kernel: int = 3
    canny_low: int = 100
    canny_high: int = 200

    def to_dict(self):
        return asdict(self)


@dataclass
class HOGConfig:
    """HOG descriptor for the SVM and KNN experts (parameters not given in the paper)."""

    image_size: int = 128
    orientations: int = 9
    pixels_per_cell: Tuple[int, int] = (8, 8)
    cells_per_block: Tuple[int, int] = (2, 2)
    block_norm: str = "L2-Hys"

    def to_dict(self):
        return asdict(self)


@dataclass
class KNNConfig:
    n_neighbors: int = 3           # k = 3 (Sec. 3.2.1)
    metric: str = "euclidean"      # L2 norm


@dataclass
class SVMConfig:
    kernel: str = "linear"         # best of 7 kernels (Sec. 3.2.4)
    C: float = 1.0
    gamma: float = 1e-3            # used by RBF / Gaussian / Laplacian / chi2 / sigmoid / poly
    degree: int = 3


@dataclass
class AugmentConfig:
    shear_range: float = 0.2
    zoom_range: float = 0.2
    horizontal_flip: bool = True
    vertical_flip: bool = False
    factor: int = 1                # >1: epoch = factor x training set, extra copies augmented


@dataclass
class DeepConfig:
    """Training of the CNN-MRI and ResNet50 experts (Sec. 3.2.2, 3.2.3)."""

    image_size: int = 256
    epochs: int = 60
    batch_size: int = 32
    learning_rate: float = 1e-3
    seed: int = 42
    augment: AugmentConfig = field(default_factory=AugmentConfig)

    def to_dict(self):
        return asdict(self)


def cnn_config() -> DeepConfig:
    """CNN-MRI on grayscale images: Adam, sparse categorical CE, 60 epochs, batch 32."""
    return DeepConfig(learning_rate=1e-3)


def resnet_config() -> DeepConfig:
    """ResNet50 on edge images, trained as in Vu & Vajda (ICPR 2024)."""
    return DeepConfig(learning_rate=1e-4, augment=AugmentConfig(factor=6))


# Split of Section 4.1: 70 % train / 30 % test (2,144 / 920 images).
TEST_SIZE = 0.30
SPLIT_SEED = 42

# Voting scenarios of Section 4.5, weights (w_ResNet50, w_CNN, w_SVM, w_KNN).
SCENARIOS = {
    "I_equal": (1, 1, 1, 1),          # 96.95 %
    "II_incremental": (4, 1, 2, 3),   # 98.15 % (ranked by individual accuracy)
    "III_resnet_x2": (2, 1, 1, 1),    # 98.36 %
}
