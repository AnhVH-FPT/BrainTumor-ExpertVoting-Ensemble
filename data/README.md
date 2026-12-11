# Data

The images are not part of this repository. Download the brain tumor dataset by
Jun Cheng from Figshare:

https://figshare.com/articles/dataset/brain_tumor_dataset/1512427

and put the zip archives (or the extracted `.mat` files) in `data/raw/`. Then, from
the repository root:

```bash
python scripts/prepare_dataset.py --raw data/raw --out data/images
python scripts/extract_features.py --images data/images --out data/features
```

Resulting layout:

```
data/
  raw/        Figshare archives / <id>.mat files
  images/     index.csv + <class>/<id>.png     original slices (uint8)
  features/   gray.npy, edges.npy, hog.npy, labels.npy, meta.json, split.json
```

Labels: 0 = glioma, 1 = meningioma, 2 = pituitary (as in the paper's figures).
`split.json` holds the 70 / 30 train / test split shared by all four experts.
