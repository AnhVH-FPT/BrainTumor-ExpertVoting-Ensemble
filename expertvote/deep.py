"""Deep experts: CNN-MRI on grayscale images (Sec. 3.2.2) and ResNet50 on
Canny edge images (Sec. 3.2.3), plus the data sequence used to train them.

Both models take a single-channel image ``(256, 256, 1)`` with values in
[0, 255]; normalisation happens inside the model.
"""

import math
from typing import Optional

import cv2
import keras
import numpy as np
from keras import layers

from .config import AugmentConfig, DeepConfig

_IMAGENET_BGR_MEAN = [103.939, 116.779, 123.68]


# --------------------------------------------------------------------------- #
# Models
# --------------------------------------------------------------------------- #
def build_cnn_mri(num_classes: int = 3, size: int = 256) -> keras.Model:
    """CNN-MRI: three conv blocks (32, 64, 128 filters, 3x3, ReLU, 2x2 max-pool),
    flatten, Dense(128, ReLU), Dropout(0.5), softmax."""
    inputs = keras.Input(shape=(size, size, 1), name="grayscale_image")
    x = layers.Rescaling(1.0 / 255, name="scale")(inputs)
    for i, filters in enumerate((32, 64, 128), 1):
        x = layers.Conv2D(filters, 3, activation="relu", name=f"conv{i}")(x)
        x = layers.MaxPooling2D(2, name=f"pool{i}")(x)
    x = layers.Flatten(name="flatten")(x)
    x = layers.Dense(128, activation="relu", name="fc")(x)
    x = layers.Dropout(0.5, name="dropout")(x)
    outputs = layers.Dense(num_classes, activation="softmax", name="predictions")(x)
    return keras.Model(inputs, outputs, name="cnn_mri")


def build_resnet50(num_classes: int = 3, size: int = 256, weights: Optional[str] = "imagenet",
                   dense_units: int = 256, dropout: float = 0.5) -> keras.Model:
    """ImageNet ResNet50 with a new classification head, fine-tuned on edge images."""
    inputs = keras.Input(shape=(size, size, 1), name="edge_image")
    x = layers.Concatenate(name="gray_to_rgb")([inputs, inputs, inputs])
    x = layers.Normalization(mean=_IMAGENET_BGR_MEAN, variance=[1.0, 1.0, 1.0],
                             name="imagenet_norm")(x)
    backbone = keras.applications.ResNet50(
        include_top=False, weights=None if weights in (None, "", "none") else weights,
        input_shape=(size, size, 3))
    x = backbone(x)
    x = layers.GlobalAveragePooling2D(name="gap")(x)
    x = layers.Dense(dense_units, activation="relu", name="fc")(x)
    x = layers.Dropout(dropout, name="dropout")(x)
    outputs = layers.Dense(num_classes, activation="softmax", name="predictions")(x)
    return keras.Model(inputs, outputs, name="resnet50_edges")


def compile_model(model: keras.Model, learning_rate: float) -> keras.Model:
    """Adam + sparse categorical cross-entropy."""
    model.compile(optimizer=keras.optimizers.Adam(learning_rate),
                  loss="sparse_categorical_crossentropy", metrics=["accuracy"])
    return model


# --------------------------------------------------------------------------- #
# Augmentation and data sequence
# --------------------------------------------------------------------------- #
def random_transform(image: np.ndarray, cfg: AugmentConfig,
                     rng: np.random.Generator, interpolation=cv2.INTER_NEAREST) -> np.ndarray:
    """Random shear / zoom / flip about the centre (ImageDataGenerator semantics)."""
    h, w = image.shape[:2]
    shear = np.deg2rad(rng.uniform(-cfg.shear_range, cfg.shear_range)) if cfg.shear_range else 0.0
    zx, zy = (rng.uniform(1 - cfg.zoom_range, 1 + cfg.zoom_range, 2)
              if cfg.zoom_range else (1.0, 1.0))
    m = np.array([[1, -np.sin(shear), 0], [0, np.cos(shear), 0], [0, 0, 1]]) @ \
        np.array([[zx, 0, 0], [0, zy, 0], [0, 0, 1]])
    cx, cy = w / 2.0 - 0.5, h / 2.0 - 0.5
    m = np.array([[1, 0, cx], [0, 1, cy], [0, 0, 1]]) @ m @ \
        np.array([[1, 0, -cx], [0, 1, -cy], [0, 0, 1]])
    out = cv2.warpAffine(image, m[:2], (w, h), flags=interpolation | cv2.WARP_INVERSE_MAP,
                         borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    if cfg.horizontal_flip and rng.random() < 0.5:
        out = out[:, ::-1]
    if cfg.vertical_flip and rng.random() < 0.5:
        out = out[::-1, :]
    return np.ascontiguousarray(out)


class ImageSequence(keras.utils.Sequence):
    """Batches ``(B, H, W, 1)`` float32 in [0, 255] with integer labels.

    With ``augment.factor > 1`` an epoch holds ``factor`` passes over the data,
    the first unchanged and the others randomly transformed.
    """

    def __init__(self, images, labels, batch_size=32, augment: Optional[AugmentConfig] = None,
                 shuffle=True, seed=0, interpolation=cv2.INTER_NEAREST, **kwargs):
        super().__init__(**kwargs)
        self.images, self.labels = images, np.asarray(labels, dtype=np.int32)
        self.batch_size, self.augment, self.shuffle = batch_size, augment, shuffle
        self.interpolation = interpolation
        self.rng = np.random.default_rng(seed)
        factor = augment.factor if augment is not None else 1
        self.items = [(i, c > 0) for c in range(max(1, factor)) for i in range(len(images))]
        self.order = np.arange(len(self.items))
        self.on_epoch_end()

    def __len__(self):
        return math.ceil(len(self.items) / self.batch_size)

    def __getitem__(self, b):
        sel = self.order[b * self.batch_size:(b + 1) * self.batch_size]
        x = np.empty((len(sel),) + self.images.shape[1:] + (1,), dtype=np.float32)
        y = np.empty(len(sel), dtype=np.int32)
        for j, k in enumerate(sel):
            i, aug = self.items[k]
            img = self.images[i]
            if aug:
                img = random_transform(img, self.augment, self.rng, self.interpolation)
            x[j, ..., 0] = img
            y[j] = self.labels[i]
        return x, y

    def on_epoch_end(self):
        if self.shuffle:
            self.rng.shuffle(self.order)


def as_input(images: np.ndarray) -> np.ndarray:
    return images.astype(np.float32)[..., None]


def train_deep(model: keras.Model, images: np.ndarray, labels: np.ndarray,
               cfg: DeepConfig, log_csv: Optional[str] = None, verbose: int = 1,
               interpolation=cv2.INTER_NEAREST):
    compile_model(model, cfg.learning_rate)
    aug = cfg.augment if cfg.augment.factor > 1 else None
    seq = ImageSequence(images, labels, cfg.batch_size, aug, True, cfg.seed, interpolation)
    callbacks = [keras.callbacks.CSVLogger(log_csv)] if log_csv else []
    return model.fit(seq, epochs=cfg.epochs, callbacks=callbacks, verbose=verbose)


def predict_proba(model: keras.Model, images: np.ndarray, batch_size: int = 32) -> np.ndarray:
    return model.predict(as_input(images), batch_size=batch_size, verbose=0).astype(np.float32)


def load_model(path: str) -> keras.Model:
    return keras.models.load_model(path, compile=False)
