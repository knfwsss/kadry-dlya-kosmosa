"""ЛР3: классификация спутниковых снимков EuroSAT свёрточной сетью (64×64, 10 классов).

Используется сохранённая модель ЛР3 (results_eurosat/satellite_cnn.keras, accuracy на тесте 0.929).
Подготовка изображения как в ноутбуке: размер 64×64, значения /255 (диапазон [0, 1]).
"""
from pathlib import Path

import numpy as np

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "models" / "lab3_eurosat_cnn.keras"
REPORT_PATH = BASE_DIR / "data" / "lab3_report.txt"
CONFUSION_PNG = BASE_DIR / "data" / "lab3_confusion_matrix.png"
SAMPLES_DIR = BASE_DIR / "data" / "samples"
IMG_SIZE = 64
CLASS_NAMES = ["AnnualCrop", "Forest", "HerbaceousVegetation", "Highway", "Industrial",
               "Pasture", "PermanentCrop", "Residential", "River", "SeaLake"]


def preprocess(image) -> np.ndarray:
    """PIL-изображение → массив (1, 64, 64, 3) в диапазоне [0, 1]."""
    img = image.convert("RGB").resize((IMG_SIZE, IMG_SIZE))
    return (np.asarray(img, dtype=np.float32) / 255.0)[None]


def predict(model, image) -> np.ndarray:
    return np.asarray(model(preprocess(image), training=False))[0]
