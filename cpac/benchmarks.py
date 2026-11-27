"""The main tables' row order, filenames and split sizes."""
from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
ASSETS = ROOT / "assets"
SEEDS = tuple(range(5))
VARIANTS = ("scalar", "diagonal", "full")
METRICS = ("std_cp_ece", "uni_cp_ece", "accuracy", "coverage", "pss")
VISION = ("clean", "gaussian_0.1", "gaussian_0.2", "gaussian_0.4", "blur_3", "blur_5",
          "blur_7", "dropout_0.1", "dropout_0.3", "dropout_0.5")
TOPIC = ("clean", "noise_0.10", "noise_0.11", "noise_0.12", "noise_0.13", "noise_0.14",
         "noise_0.15", "noise_0.20", "typo_10", "typo_20", "typo_30", "typo_40", "typo_50")
CONDITIONS = {"vit-large": VISION, "vit-base": VISION, "gpt2": TOPIC}
PREFIX = {"vit-base": "google_vit_base_patch16_224", "vit-large": "google_vit_large_patch16_224",
          "resnet101": "resnet101_imagenet1k_v1", "resnet101-v2": "resnet101_imagenet1k_v2"}


def imagenet_name(model, condition):
    if condition == "clean":
        suffix = "sigma_0p0"
    else:
        group, level = condition.split("_")
        if group == "gaussian":
            group = "sigma"
        if group == "blur":
            level += ".0"
        suffix = f"{group}_{level.replace('.', 'p')}"
    return f"{PREFIX[model]}_{suffix}"


def dense_arrays(model, condition, data_root):
    if model == "gpt2":
        path = ASSETS / "gpt2" / f"{condition}.npz"
        with np.load(path, allow_pickle=False) as data:
            logits, labels = data["logits"], data["labels"]
        shape = (2247, 120)
    else:
        directory = Path(data_root) / imagenet_name(model, condition)
        if not (directory / "logits.npy").is_file() or not (directory / "labels.npy").is_file():
            raise FileNotFoundError(f"Missing logits.npy or labels.npy in {directory}. "
                                    "See docs/experiments.md for the ImageNet preparation command.")
        logits = np.load(directory / "logits.npy", mmap_mode="r", allow_pickle=False)
        labels = np.load(directory / "labels.npy", mmap_mode="r", allow_pickle=False)
        shape = (50000, 1000)
    if logits.shape != shape or labels.shape != (shape[0],):
        raise ValueError(f"{model}/{condition} expects {shape} logits and {shape[0]} labels")
    if logits.dtype.kind != "f" or not np.isfinite(logits).all():
        raise ValueError("Logits must be finite floating-point values")
    if labels.dtype.kind not in "iu" or np.min(labels) < 0 or np.max(labels) >= shape[1]:
        raise ValueError("Labels must be zero-based integer class indices")
    return logits, labels


def fingerprint(*arrays):
    digest = hashlib.sha256()
    for a in arrays:
        digest.update(str((a.shape, a.dtype.str)).encode())
        digest.update(memoryview(np.ascontiguousarray(a)).cast("B"))
    return digest.hexdigest()
