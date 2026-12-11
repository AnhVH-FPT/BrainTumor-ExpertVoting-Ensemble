"""Convert the Figshare brain tumor dataset (.mat) to PNG images + index.csv.

Usage
-----
    # 1) download the four zip archives from
    #    https://figshare.com/articles/dataset/brain_tumor_dataset/1512427
    #    into data/raw/  (zip files or already extracted .mat files)
    python scripts/prepare_dataset.py --raw data/raw --out data/images

    # alternative: an image-folder copy of the dataset (data/xxx/<class>/*.png)
    python scripts/prepare_dataset.py --from-folders data/xxx --out data/images
"""

import argparse
import os
import shutil
import sys
import zipfile
from collections import Counter
from pathlib import Path

import cv2

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from expertvote.data import Sample, find_mat_files, index_from_folders, read_mat, write_index  # noqa: E402
from expertvote.preprocessing import to_uint8  # noqa: E402


def extract_zips(raw: Path) -> None:
    for zf in sorted(raw.glob("*.zip")):
        target = raw / zf.stem
        if target.exists():
            continue
        print(f"extracting {zf.name}")
        with zipfile.ZipFile(zf) as z:
            z.extractall(target)
        # Figshare ships the image archives inside one outer zip
        extract_zips(target)


def from_mat(raw: str, out: str):
    extract_zips(Path(raw))
    files = find_mat_files(raw)
    if not files:
        sys.exit(f"no <id>.mat files found under {raw}")
    samples = []
    for k, path in enumerate(files, 1):
        image, label, pid = read_mat(str(path))
        s = Sample(id=path.stem, image="", label=label, pid=pid)
        s.image = f"{s.class_name}/{path.stem}.png"
        os.makedirs(os.path.join(out, s.class_name), exist_ok=True)
        cv2.imwrite(os.path.join(out, s.image), to_uint8(image))
        samples.append(s)
        if k % 500 == 0 or k == len(files):
            print(f"  {k}/{len(files)}")
    return samples


def from_folders(src: str, out: str):
    samples = index_from_folders(src)
    for s in samples:
        dst = os.path.join(out, s.image)
        os.makedirs(os.path.dirname(dst), exist_ok=True)
        shutil.copy2(os.path.join(src, s.image), dst)
    return samples


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--raw", help="folder with the Figshare zip / .mat files")
    src.add_argument("--from-folders", help="folder laid out as <class>/<image>")
    ap.add_argument("--out", default="data/images")
    args = ap.parse_args()

    os.makedirs(args.out, exist_ok=True)
    samples = from_mat(args.raw, args.out) if args.raw else from_folders(args.from_folders, args.out)
    write_index(samples, os.path.join(args.out, "index.csv"))
    counts = Counter(s.class_name for s in samples)
    patients = {c: len({s.pid for s in samples if s.class_name == c and s.pid}) for c in counts}
    print(f"wrote {len(samples)} images to {args.out}")
    for c, n in sorted(counts.items()):
        print(f"  {c:<11} slices={n:<5} patients={patients[c]}")


if __name__ == "__main__":
    main()
