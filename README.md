# An Expert Voting System for Brain Tumor Classification Using MRI Images

[![Paper](https://img.shields.io/badge/Procedia%20CS-RTIP2R%202024-orange.svg)](https://www.sciencedirect.com/science/article/pii/S1877050925009512)
[![DOI](https://img.shields.io/badge/DOI-10.1016%2Fj.procs.2025.03.207-informational.svg)](https://doi.org/10.1016/j.procs.2025.03.207)
[![Python](https://img.shields.io/badge/Python-3.9%2B-3776AB.svg)](https://www.python.org/)
[![TensorFlow](https://img.shields.io/badge/TensorFlow-2.x-FF6F00.svg)](https://www.tensorflow.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

Official code for the paper

> **Ha Anh Vu, K.C. Santosh and Szilárd Vajda**, *An expert voting system for brain tumor classification using MRI images*.
> Procedia Computer Science, vol. 260, pp. 316–324, 2025.
> Seventh International Conference on Recent Trends in Image Processing and Pattern Recognition (RTIP2R-2024).
>
> 📄 Paper (open access): <https://www.sciencedirect.com/science/article/pii/S1877050925009512>
> 🔗 DOI: <https://doi.org/10.1016/j.procs.2025.03.207>

Central Washington University (Computer Science Department, Ellensburg, WA, USA) and University of South Dakota (Computer Science Department, Vermillion, SD, USA).

---

## Overview

Instead of relying on a single network, the system imitates a panel of radiologists: four **experts**, each trained on a **different representation** of the MRI slice, cast weighted votes for the tumor type (glioma, meningioma, pituitary).

| Expert | Representation | Classifier | Accuracy (paper) |
|---|---|---|:---:|
| HOG-KNN | Histogram of Oriented Gradients | K-nearest neighbours, k = 3, L2 distance | 95.86 % |
| HOG-SVM | Histogram of Oriented Gradients | SVM, linear kernel | 95.54 % |
| Canny-ResNet50 | Canny edge images | ResNet50 (ImageNet, fine-tuned) | 96.63 % |
| CNN-MRI | Original grayscale images | custom 3-block CNN | 94.13 % |
| **Voting system** | all of the above | weighted voting, w = (2, 1, 1, 1) | **98.36 %** |

```
                        ┌──────────────── grayscale (256×256) ───────────────► CNN-MRI ──┐
                        │                                                                 │
 MRI image ─► convert ──┼──► Canny edge image (256×256) ─────────────────────► ResNet50 ─┤
                        │                                                                 ├─► weighted voting ─► class
                        └──► HOG features ──┬────────────────────────────────► KNN ──────┤
                                            └────────────────────────────────► SVM ──────┘
```

The final decision (Eq. 1 of the paper) is

$$y_{\text{final}} = \arg\max_c \sum_{i=1}^{n} w_i \, p_{i,c}$$

where $p_{i,c}$ is the confidence of classifier $i$ for class $c$ and $w_i$ its weight.

## Method

### Data representations (Section 3.1)

* **HOG features** – gradient structure and shape of the slice ([`expertvote/features.py`](expertvote/features.py)).
* **Canny edge images** – tumor contours, obtained with the pipeline of our ICPR 2024 paper ([BrainTumor-EdgeDetection-DeepLearning](https://doi.org/10.1007/978-3-031-78201-5_15)): Gaussian blur 5×5 → BCET contrast enhancement → K-means (K = 4) → opening/closing 3×3 → Canny (100 / 200) ([`expertvote/preprocessing.py`](expertvote/preprocessing.py)).
* **Grayscale images** – the original slice resized to 256×256.

### Classifiers (Section 3.2)

* **KNN** – k = 3, Euclidean (L2) distance, on HOG features.
* **CNN-MRI** – input 256×256×1; Conv(32, 3×3, ReLU) + MaxPool 2×2 → Conv(64, 3×3, ReLU) + MaxPool 2×2 → Conv(128, 3×3, ReLU) + MaxPool 2×2 → Flatten → Dense(128, ReLU) → Dropout(0.5) → softmax(3). Adam, sparse categorical cross-entropy, 60 epochs, batch size 32 ([`expertvote/deep.py`](expertvote/deep.py)).
* **ResNet50** – ImageNet weights, top layers replaced by a new classification head, fine-tuned on the edge images.
* **SVM** – on HOG features; seven kernels were compared (Linear, RBF, Polynomial, Sigmoid, Chi-Square, Laplacian, Gaussian) and the **linear** kernel was kept ([`expertvote/classical.py`](expertvote/classical.py), [`scripts/compare_svm_kernels.py`](scripts/compare_svm_kernels.py)).

### Voting scenarios (Section 4.5)

Weights are given as (w₁ ResNet50, w₂ CNN-MRI, w₃ SVM, w₄ KNN):

| Scenario | Weights | Accuracy (paper) |
|---|:---:|:---:|
| I – equal votes | (1, 1, 1, 1) | 96.95 % |
| II – incremental, by individual accuracy | (4, 1, 2, 3) | 98.15 % |
| III – ResNet50 gets two votes | **(2, 1, 1, 1)** | **98.36 %** |

Implemented in [`expertvote/voting.py`](expertvote/voting.py); the scenarios are defined in [`expertvote/config.py`](expertvote/config.py).

## Results reported in the paper

Dataset: Figshare brain tumor dataset, 70 % train (2,144 images) / 30 % test (920 images: 428 glioma, 213 meningioma, 279 pituitary).

| Expert | Glioma P / R / F1 | Meningioma P / R / F1 | Pituitary P / R / F1 | Accuracy |
|---|:---:|:---:|:---:|:---:|
| KNN (HOG) | 0.93 / 0.99 / 0.96 | 0.98 / 0.85 / 0.91 | 0.99 / 0.97 / 0.99 | 95.86 % |
| CNN-MRI (grayscale) | 0.96 / 0.95 / 0.95 | 0.87 / 0.89 / 0.98 | 0.97 / 0.97 / 0.97 | 94.13 % |
| ResNet50 (edges) | 0.97 / 0.98 / 0.98 | 0.93 / 0.96 / 0.94 | 0.99 / 0.95 / 0.97 | 96.63 % |
| SVM (HOG) | 0.96 / 0.96 / 0.96 | 0.93 / 0.96 / 0.94 | 0.99 / 0.98 / 0.99 | 95.54 % |

Confusion matrix of the best voting scheme (scenario III, rows = true, columns = predicted; 0 glioma, 1 meningioma, 2 pituitary):

|   | 0 | 1 | 2 |
|---|:---:|:---:|:---:|
| **0** | 424 | 4 | 0 |
| **1** | 6 | 207 | 0 |
| **2** | 2 | 3 | 274 |

**Comparison with other methods on the same dataset (Table 6, excerpt)**

| Method | Model | Acc. (%) | Details |
|---|---|:---:|---|
| Vu & Vajda (ICPR 2024) | ResNet50 | 96.53 | Train 2,144 / test 920 |
| Siar et al. | AlexNet, VGG-16, VGG-19, ResNet50 (ensemble) | 97.55 | Train 2,450 / test 614 |
| Munira et al. | 23-layer CNN, Random Forest, SVM (ensemble) | 96.52 | Train 2,298 / test 766 |
| Bogacsovics et al. | AlexNet, MobileNetv2, EfficientNet, ShuffleNetv2 (ensemble) | 92.0 | Train 2,450 / test 614 |
| **Proposed** | **ResNet50, KNN, SVM, CNN-MRI (voting)** | **98.36** | **Train 2,144 / test 920** |

See the paper for the full table.

## Repository structure

```
BrainTumor-ExpertVoting-Ensemble/
├── expertvote/                 # Python package
│   ├── config.py               # hyper-parameters, split, voting scenarios
│   ├── data.py                 # Figshare .mat reader, index.csv
│   ├── preprocessing.py        # Canny edge pipeline (blur, BCET, K-means, morphology, Canny)
│   ├── features.py             # HOG, edge and grayscale representations
│   ├── store.py                # feature cache + shared 70/30 split
│   ├── classical.py            # KNN and SVM (7 kernels)
│   ├── deep.py                 # CNN-MRI, ResNet50, augmentation, training
│   ├── voting.py               # weighted voting (Eq. 1), weight grid search
│   ├── experiment.py           # train experts, evaluate voting scenarios
│   ├── metrics.py, utils.py
├── scripts/
│   ├── prepare_dataset.py      # .mat -> PNG + index.csv
│   ├── extract_features.py     # HOG / edges / grayscale + split
│   ├── train.py                # train one expert or all
│   ├── compare_svm_kernels.py  # the seven SVM kernels
│   ├── vote.py                 # voting scenarios I-III, custom weights, grid search
│   ├── run_all.py              # full experiment
│   └── predict.py              # classify new slices
├── tests/                      # unit tests + end-to-end smoke test
├── data/README.md              # how to obtain the dataset
├── requirements.txt, pyproject.toml, CITATION.cff, LICENSE
```

## Installation

```bash
git clone https://github.com/<your-username>/BrainTumor-ExpertVoting-Ensemble.git
cd BrainTumor-ExpertVoting-Ensemble
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

TensorFlow 2.12 or later (Keras 2 or Keras 3). A GPU is recommended for the CNN-MRI and ResNet50 experts.

## Dataset

Brain tumor dataset by Jun Cheng (Figshare): <https://figshare.com/articles/dataset/brain_tumor_dataset/1512427>

| Class | Patients | MRI slices |
|---|:---:|:---:|
| Meningioma | 82 | 708 |
| Glioma | 91 | 1,426 |
| Pituitary | 60 | 930 |
| **Total** | **233** | **3,064** |

```bash
python scripts/prepare_dataset.py --raw data/raw --out data/images
python scripts/extract_features.py --images data/images --out data/features
```

See [`data/README.md`](data/README.md). An image-folder copy of the dataset (`<root>/<class>/*.png`) also works: `python scripts/prepare_dataset.py --from-folders <root> --out data/images`.

## Usage

### Full experiment

```bash
python scripts/run_all.py
```

trains the four experts on the same split and evaluates the three voting scenarios plus a grid search over integer weights 0–4.

### Step by step

```bash
python scripts/train.py --model knn                 # HOG-KNN (k = 3)
python scripts/train.py --model svm --kernel linear # HOG-SVM
python scripts/train.py --model cnn                 # CNN-MRI on grayscale images
python scripts/train.py --model resnet50            # ResNet50 on Canny edge images

python scripts/compare_svm_kernels.py               # Sec. 3.2.4: seven kernels
python scripts/vote.py                              # scenarios I, II, III + grid search
python scripts/vote.py --weights 2 1 1 1 --no-search
```

Training options: `--k`, `--kernel`, `--C`, `--epochs`, `--batch-size`, `--lr`, `--aug-factor`, `--weights`, `--seed` (see `--help`).

### Outputs

```
outputs/
├── probs/{resnet50,cnn,svm,knn}.npy     # test-set confidences p_{i,c} of each expert
├── knn/ svm/                            # model.joblib, metrics.json, classification_report.txt, confusion_matrix.png
├── cnn/ resnet50/                       # model.keras, history.csv, metrics.json, ...
├── svm_kernels.csv                      # kernel comparison
└── voting/
    ├── voting_results.json              # individual + scenario metrics, top-10 grid weights
    ├── summary.txt
    └── confusion_<scenario>.png         # Figs. 6-8
```

### Inference on new slices

```bash
python scripts/predict.py slice1.png slice2.png --weights 2 1 1 1
```

prints the voted class, its confidence and the vote of every expert.

## Implementation notes

The paper fixes the settings above. Details it does not report use these defaults (all configurable in [`expertvote/config.py`](expertvote/config.py) or on the command line):

* **Split**: one stratified random 70 / 30 split (seed 42), image level, shared by all experts so their confidences can be combined.
* **HOG**: slice resized to 128×128, 9 orientations, 8×8 pixels per cell, 2×2 cells per block, L2-Hys normalisation.
* **SVM confidences**: Platt scaling (`SVC(probability=True)`); KNN confidences are the neighbour vote fractions. The Gaussian kernel uses a fixed γ = 1e-3, RBF scikit-learn's automatic γ; Chi-Square and Laplacian are precomputed-kernel SVMs.
* **CNN-MRI**: pixel values scaled to [0, 1] inside the model, learning rate 1e-3, no augmentation.
* **ResNet50**: head GAP → Dense(256, ReLU) → Dropout(0.5) → softmax, full fine-tuning, learning rate 1e-4, 60 epochs, batch size 32, shear / zoom / flip augmentation ×6 as in the ICPR 2024 paper.
* **Grid search** over weights is evaluated on the test set and is therefore an analysis tool; choose weights on a validation split for deployment.

Numbers obtained with this code may differ slightly from the paper because of these choices and GPU non-determinism.

## Tests

```bash
pytest
```

Covers the HOG / edge / grayscale representations, the voting equation and scenarios, all seven SVM kernels, and an end-to-end run (features → four experts → voting) on small synthetic images.

## Citation

```bibtex
@article{vu2025expertvoting,
  author  = {Vu, Ha Anh and Santosh, K.C. and Vajda, Szil{\'a}rd},
  title   = {An expert voting system for brain tumor classification using {MRI} images},
  journal = {Procedia Computer Science},
  volume  = {260},
  pages   = {316--324},
  year    = {2025},
  note    = {Seventh International Conference on Recent Trends in Image Processing and Pattern Recognition (RTIP2R-2024)},
  doi     = {10.1016/j.procs.2025.03.207},
  url     = {https://www.sciencedirect.com/science/article/pii/S1877050925009512}
}
```

The Canny-ResNet50 expert builds on:

```bibtex
@inproceedings{vu2025advancing,
  author    = {Vu, Ha Anh and Vajda, Szil{\'a}rd},
  title     = {Advancing Brain Tumor Diagnosis: A Hybrid Approach Using Edge Detection and Deep Learning},
  booktitle = {Pattern Recognition. ICPR 2024},
  series    = {Lecture Notes in Computer Science},
  pages     = {226--241},
  publisher = {Springer Nature Switzerland},
  year      = {2025},
  doi       = {10.1007/978-3-031-78201-5_15}
}
```

Dataset:

```bibtex
@misc{cheng2017braintumor,
  author       = {Cheng, Jun},
  title        = {Brain Tumor Dataset},
  year         = {2017},
  publisher    = {figshare},
  doi          = {10.6084/m9.figshare.1512427.v5}
}
```

## License

Code released under the [MIT License](LICENSE). The paper is open access under CC BY-NC-ND 4.0. The dataset is subject to its own terms on Figshare.

## Contact

Ha Anh Vu — HaAnh.Vu@cwu.edu

> This software is for research purposes only and is not a medical device. It must not be used for clinical diagnosis.
