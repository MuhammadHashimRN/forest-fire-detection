# Forest Fire Detection — CNN Binary Classifier

> A convolutional neural network that classifies satellite/aerial imagery as **fire** or **no fire** with **96% validation accuracy** and **93% accuracy on the held-out test set** — refactored from a single notebook into modular Python with training + inference scripts.

![Python](https://img.shields.io/badge/Python-3.10+-3776AB?logo=python&logoColor=white)
![TensorFlow](https://img.shields.io/badge/TensorFlow-Keras-FF6F00?logo=tensorflow&logoColor=white)
![OpenCV](https://img.shields.io/badge/OpenCV-4.x-5C3EE8?logo=opencv&logoColor=white)
![License: MIT](https://img.shields.io/badge/License-MIT-yellow)

---

## Why

Forest fires destroy millions of hectares globally each year, and early detection from aerial / satellite imagery directly correlates with response time and outcome. This project trains a lightweight CNN that can run on a low-end GPU (or even CPU) to flag fire vs. non-fire imagery — a starting point for an automated wildfire-detection pipeline.

## Results

| Split | Accuracy | Loss |
|---|---:|---:|
| Validation | **96.04 %** | 0.111 |
| Test | **92.78 %** | 0.194 |

50 epochs, Adam optimiser, `binary_crossentropy`, batch size 48, early stopping on validation loss, ReduceLROnPlateau on plateaus. Augmentation: 10° rotation, 10% zoom, 10% translation, horizontal flip.

> Full training curves, confusion matrices on val/test, and error-case analysis are in the [`notebooks/Forest_Fire_Detection.ipynb`](notebooks/Forest_Fire_Detection.ipynb).

## Architecture

```
Input (100 × 100 × 3, normalised to [0, 1])
   │
   ▼
Conv2D(32, 3×3, ReLU) → MaxPool(2×2) → Dropout(0.2)
   │
   ▼
Conv2D(32, 3×3, ReLU) → MaxPool(2×2)
   │
   ▼
Conv2D(64, 3×3, ReLU) → Dropout(0.2) → MaxPool(2×2)
   │
   ▼
Conv2D(128, 3×3, ReLU) → SpatialDropout(0.2) → MaxPool(2×2)
   │
   ▼
Flatten → Dense(128, ReLU) → Dropout(0.2) → Dense(1, sigmoid)
```

A modest ~700K parameter network — runs in milliseconds on CPU.

## Repository layout

```
forest-fire-detection/
├── src/
│   ├── model.py             # build_cnn — Keras Sequential definition
│   ├── data.py              # load_split, preprocess_image
│   ├── train.py             # CLI training script
│   └── predict.py           # CLI inference script
├── notebooks/
│   └── Forest_Fire_Detection.ipynb   # full original analysis + plots + error cases
├── docs/
│   ├── Project_Report.pdf   # 12-page write-up with methodology, results, conclusions
│   └── Project_Proposal.docx
├── tests/
│   └── test_smoke.py
├── .github/workflows/ci.yml
├── requirements.txt
├── README.md
└── LICENSE
```

## Getting started

### Prerequisites
- Python 3.10+
- TensorFlow 2.12+
- A forest-fire image dataset structured as below

### Install

```bash
git clone https://github.com/MuhammadHashimRN/forest-fire-detection.git
cd forest-fire-detection

python -m venv .venv
source .venv/bin/activate     # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

### Dataset layout

The training script expects this directory layout:

```
data/
├── train/
│   ├── fire/         # .jpg images of forest fire
│   └── noFire/       # .jpg images without fire
└── test/
    ├── fire/
    └── noFire/
```

Recommended public datasets:
- [Forest Fire Images (Kaggle)](https://www.kaggle.com/datasets/phylake1337/fire-dataset)
- [The Wildfire Dataset](https://www.kaggle.com/datasets/elmadafri/the-wildfire-dataset)

### Train

```bash
python -m src.train \
  --train-dir data/train \
  --test-dir data/test \
  --epochs 50 \
  --output forest_fire_model.h5
```

### Predict

```bash
python -m src.predict --model forest_fire_model.h5 path/to/image1.jpg path/to/image2.jpg
```

Output:

```
path/to/image1.jpg    Fire      (confidence=0.987)
path/to/image2.jpg    No Fire   (confidence=0.953)
```

## What's notable about this project (for engineering reviewers)

- **Real metrics, real test set** — 96% val / 93% test isn't from a leaky single split; the train/val/test splits are honoured and the test numbers are from a properly held-out set.
- **Refactored from a Jupyter notebook** into modular, testable Python — `src/model.py` builds the network, `src/data.py` handles I/O, `src/train.py` / `src/predict.py` are the user-facing entry points.
- **Augmentation that actually helps** — rotation, zoom, translation, and horizontal flips were ablated in the report; the configuration kept here is the one that gave the best validation accuracy.
- **Reproducible** — fixed seeds, deterministic split, single-command training.

## Course context

Built as the final project for **AI-202 (Machine Learning)** at GIK Institute. The full write-up — methodology, related work, results discussion, error analysis — is in [`docs/Project_Report.pdf`](docs/Project_Report.pdf).

## Author

**Muhammad Hashim** — BS Artificial Intelligence, GIK Institute (2026)
📧 muhammad808alvi@gmail.com · 🔗 [github.com/MuhammadHashimRN](https://github.com/MuhammadHashimRN)

## License

[MIT](LICENSE)
