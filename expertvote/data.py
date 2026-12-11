"""Reading the Figshare brain tumor dataset (Cheng, 2017) and building an index.

The dataset (https://figshare.com/articles/dataset/brain_tumor_dataset/1512427)
contains 3,064 T1-weighted contrast-enhanced slices from 233 patients, stored
as MATLAB v7.3 files ``<id>.mat`` with a struct ``cjdata``:

    cjdata.label        1 = meningioma, 2 = glioma, 3 = pituitary tumor
    cjdata.PID          patient id
    cjdata.image        512 x 512 int16 image
    cjdata.tumorBorder  tumor border coordinates
    cjdata.tumorMask    binary tumor mask

Only ``label``, ``PID`` and ``image`` are used by this method.
"""

import csv
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, List, Optional

import numpy as np

from . import CLASS_NAMES, FIGSHARE_LABELS

INDEX_FIELDS = ("id", "image", "label", "class_name", "pid")
IMAGE_EXTENSIONS = (".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff")


@dataclass
class Sample:
    id: str
    image: str          # path relative to the dataset root
    label: int          # 0 = glioma, 1 = meningioma, 2 = pituitary
    pid: str = ""

    @property
    def class_name(self) -> str:
        return CLASS_NAMES[self.label]


# --------------------------------------------------------------------------- #
# .mat reader
# --------------------------------------------------------------------------- #
def _decode_pid(arr) -> str:
    arr = np.asarray(arr).ravel()
    if arr.dtype.kind in "ui":
        return "".join(chr(int(c)) for c in arr if int(c) != 0).strip()
    return str(arr.tolist())


def read_mat(path: str):
    """Return ``(image int16 HxW, label, pid)``; label follows ``CLASS_NAMES``."""
    try:
        import h5py

        with h5py.File(path, "r") as f:
            cj = f["cjdata"]
            # MATLAB stores arrays column-major -> transpose.
            image = np.array(cj["image"]).T
            label = int(np.array(cj["label"]).ravel()[0])
            pid = _decode_pid(cj["PID"])
    except OSError:
        # Older MATLAB format (< v7.3)
        from scipy.io import loadmat

        cj = loadmat(path, squeeze_me=True, struct_as_record=False)["cjdata"]
        image = np.asarray(cj.image)
        label = int(cj.label)
        pid = str(cj.PID)
    return image, FIGSHARE_LABELS[label], pid


def find_mat_files(root: str) -> List[Path]:
    files = [p for p in Path(root).rglob("*.mat") if p.stem.isdigit()]
    return sorted(files, key=lambda p: int(p.stem))


# --------------------------------------------------------------------------- #
# Index CSV
# --------------------------------------------------------------------------- #
def write_index(samples: Iterable[Sample], path: str) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(INDEX_FIELDS)
        for s in samples:
            writer.writerow([s.id, s.image, s.label, s.class_name, s.pid])


def read_index(path: str) -> List[Sample]:
    with open(path, newline="", encoding="utf-8") as f:
        return [Sample(r["id"], r["image"], int(r["label"]), r.get("pid", ""))
                for r in csv.DictReader(f)]


def index_from_folders(root: str) -> List[Sample]:
    """Index an image-folder dataset laid out as ``root/<class_name>/*.png``.

    Folder names are matched case-insensitively against ``CLASS_NAMES``
    (``pituitary_tumor`` / ``meningioma_tumor`` style names also work).
    """
    samples: List[Sample] = []
    root_path = Path(root)
    for folder in sorted(p for p in root_path.iterdir() if p.is_dir()):
        name = folder.name.lower()
        label: Optional[int] = None
        for i, cname in enumerate(CLASS_NAMES):
            if name.startswith(cname[:4]):
                label = i
        if label is None:
            continue
        for img in sorted(folder.iterdir()):
            if img.suffix.lower() in IMAGE_EXTENSIONS:
                rel = img.relative_to(root_path).as_posix()
                samples.append(Sample(f"{folder.name}/{img.stem}", rel, label))
    return samples
