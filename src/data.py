"""Data loading + preprocessing for the forest-fire dataset."""
from __future__ import annotations

import pathlib as pl
from typing import Iterable

import cv2
import numpy as np

CLASS_MAP = {"fire": 0, "noFire": 1, "no_fire": 1, "Non_Fire": 1}


def load_split(split_dir: str | pl.Path, img_size: int = 100) -> tuple[np.ndarray, np.ndarray]:
    """Load a train/test split from a directory layout like:

        split_dir/
          fire/*.jpg
          noFire/*.jpg
    """
    split_dir = pl.Path(split_dir)
    X, y = [], []
    for class_name, label in (("fire", 0), ("noFire", 1)):
        cls_dir = split_dir / class_name
        if not cls_dir.exists():
            continue
        for img_path in sorted(cls_dir.glob("*.jpg")):
            img = cv2.imread(str(img_path))
            if img is None:
                continue
            img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            img = cv2.resize(img, (img_size, img_size))
            X.append(img)
            y.append(label)
    return np.array(X, dtype="float32") / 255.0, np.array(y, dtype="int32")


def preprocess_image(image_path: str | pl.Path, img_size: int = 100) -> np.ndarray:
    """Load one image and prepare it for `model.predict`."""
    img = cv2.imread(str(image_path))
    if img is None:
        raise FileNotFoundError(image_path)
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    img = cv2.resize(img, (img_size, img_size))
    img = img.astype("float32") / 255.0
    return np.expand_dims(img, axis=0)
