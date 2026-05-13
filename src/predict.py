"""Run a trained forest-fire CNN against image paths from the CLI."""
from __future__ import annotations

import argparse
import sys

from tensorflow.keras.models import load_model

from .data import preprocess_image


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="forest_fire_model.h5")
    parser.add_argument("--img-size", type=int, default=100)
    parser.add_argument("images", nargs="+")
    args = parser.parse_args(argv)

    model = load_model(args.model)

    for path in args.images:
        img = preprocess_image(path, args.img_size)
        prob = float(model.predict(img, verbose=0)[0][0])
        label = "Fire" if prob < 0.5 else "No Fire"
        confidence = 1 - prob if label == "Fire" else prob
        print(f"{path}\t{label}\t(confidence={confidence:.3f})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
