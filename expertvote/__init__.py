"""Expert voting system for brain tumor classification from MRI images.

Implementation of:
    Ha Anh Vu, K.C. Santosh and Szilárd Vajda,
    "An expert voting system for brain tumor classification using MRI images",
    Procedia Computer Science 260 (2025) 316-324 (RTIP2R 2024).
    https://doi.org/10.1016/j.procs.2025.03.207
"""

__version__ = "1.0.0"

# Class indices follow the paper's confusion matrices (Figs. 6-8):
# 0 = glioma, 1 = meningioma, 2 = pituitary.
CLASS_NAMES = ("glioma", "meningioma", "pituitary")
GLIOMA, MENINGIOMA, PITUITARY = 0, 1, 2

# Figshare cjdata.label: 1 = meningioma, 2 = glioma, 3 = pituitary
FIGSHARE_LABELS = {1: MENINGIOMA, 2: GLIOMA, 3: PITUITARY}

# The four experts, in the order of the paper's weights (w1..w4).
MODEL_NAMES = ("resnet50", "cnn", "svm", "knn")
