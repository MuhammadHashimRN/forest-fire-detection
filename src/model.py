"""CNN architecture for binary forest-fire image classification."""
from __future__ import annotations

from tensorflow.keras.layers import (
    Conv2D,
    Dense,
    Dropout,
    Flatten,
    MaxPooling2D,
    SpatialDropout2D,
)
from tensorflow.keras.models import Sequential


def build_cnn(img_size: int = 100) -> Sequential:
    """Build the 4-block CNN classifier described in the project report.

    Architecture:
      Conv(32) → Pool → Dropout(0.2)
      Conv(32) → Pool
      Conv(64) → Dropout(0.2) → Pool
      Conv(128) → SpatialDropout(0.2) → Pool
      Flatten → Dense(128) → Dropout(0.2) → Dense(1, sigmoid)
    """
    model = Sequential(
        [
            Conv2D(32, (3, 3), input_shape=(img_size, img_size, 3), activation="relu"),
            MaxPooling2D(pool_size=(2, 2)),
            Dropout(0.2),
            Conv2D(32, (3, 3), activation="relu"),
            MaxPooling2D(pool_size=(2, 2)),
            Conv2D(64, (3, 3), activation="relu"),
            Dropout(0.2),
            MaxPooling2D(pool_size=(2, 2)),
            Conv2D(128, (3, 3), activation="relu"),
            SpatialDropout2D(0.2),
            MaxPooling2D(pool_size=(2, 2)),
            Flatten(),
            Dense(128, activation="relu"),
            Dropout(0.2),
            Dense(1, activation="sigmoid"),
        ]
    )
    model.compile(optimizer="adam", loss="binary_crossentropy", metrics=["accuracy"])
    return model
