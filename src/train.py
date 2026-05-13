"""Train the forest-fire CNN."""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
from sklearn.model_selection import train_test_split
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau
from tensorflow.keras.preprocessing.image import ImageDataGenerator

from .data import load_split
from .model import build_cnn


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--train-dir", required=True, help="dir with fire/ and noFire/ subdirs (combined train+val)")
    parser.add_argument("--test-dir", required=True, help="dir with fire/ and noFire/ subdirs (test split)")
    parser.add_argument("--img-size", type=int, default=100)
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--batch-size", type=int, default=48)
    parser.add_argument("--val-frac", type=float, default=0.3)
    parser.add_argument("--output", default="forest_fire_model.h5")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args(argv)

    np.random.seed(args.seed)

    print(f"Loading training data from {args.train_dir} ...")
    X, y = load_split(args.train_dir, args.img_size)
    print(f"Loading test data from {args.test_dir} ...")
    X_test, y_test = load_split(args.test_dir, args.img_size)

    print(f"Train+val: {len(X)}  Test: {len(X_test)}")
    X_train, X_val, y_train, y_val = train_test_split(
        X, y, train_size=1 - args.val_frac, shuffle=True, random_state=args.seed
    )

    datagen = ImageDataGenerator(
        rotation_range=10,
        zoom_range=0.1,
        width_shift_range=0.1,
        height_shift_range=0.1,
        horizontal_flip=True,
    )

    model = build_cnn(args.img_size)
    model.summary()

    callbacks = [
        EarlyStopping(monitor="val_loss", mode="min", patience=30, restore_best_weights=True),
        ReduceLROnPlateau(monitor="val_loss", factor=0.2, patience=5),
    ]

    model.fit(
        datagen.flow(X_train, y_train, batch_size=args.batch_size),
        epochs=args.epochs,
        validation_data=(X_val, y_val),
        callbacks=callbacks,
    )

    val_loss, val_acc = model.evaluate(X_val, y_val, verbose=0)
    test_loss, test_acc = model.evaluate(X_test, y_test, verbose=0)
    print(f"Validation: loss={val_loss:.4f} acc={val_acc*100:.2f}%")
    print(f"Test:       loss={test_loss:.4f} acc={test_acc*100:.2f}%")

    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    model.save(args.output)
    print(f"Saved model to {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
