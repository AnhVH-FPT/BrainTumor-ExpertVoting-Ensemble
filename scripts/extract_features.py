"""Compute the three representations (HOG, Canny edges, grayscale) and the split.

    python scripts/extract_features.py --images data/images --out data/features
"""

import argparse
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from expertvote.config import SPLIT_SEED, TEST_SIZE, HOGConfig, PreprocessConfig  # noqa: E402
from expertvote.store import build_cache  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--images", default="data/images")
    ap.add_argument("--out", default="data/features")
    ap.add_argument("--workers", type=int, default=os.cpu_count())
    ap.add_argument("--test-size", type=float, default=TEST_SIZE)
    ap.add_argument("--seed", type=int, default=SPLIT_SEED, help="seed of the 70/30 split")
    h = HOGConfig()
    ap.add_argument("--hog-size", type=int, default=h.image_size)
    ap.add_argument("--hog-orientations", type=int, default=h.orientations)
    ap.add_argument("--hog-cell", type=int, default=h.pixels_per_cell[0])
    ap.add_argument("--hog-block", type=int, default=h.cells_per_block[0])
    e = PreprocessConfig()
    ap.add_argument("--canny-low", type=int, default=e.canny_low)
    ap.add_argument("--canny-high", type=int, default=e.canny_high)
    args = ap.parse_args()

    hog_cfg = HOGConfig(image_size=args.hog_size, orientations=args.hog_orientations,
                        pixels_per_cell=(args.hog_cell, args.hog_cell),
                        cells_per_block=(args.hog_block, args.hog_block))
    edge_cfg = PreprocessConfig(canny_low=args.canny_low, canny_high=args.canny_high)
    build_cache(args.images, args.out, edge_cfg, hog_cfg, args.workers, args.test_size, args.seed)
    print(f"features written to {args.out}")


if __name__ == "__main__":
    main()
