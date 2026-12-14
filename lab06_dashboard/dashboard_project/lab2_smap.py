"""ЛР2: классификация окон телеметрии SMAP (0 — норма, 1 — неисправность).

Подготовка данных, разбиение блоками, SMOTE и сеть 150→64→32→16→1 повторяют ноутбук ЛР2
(`lab2_classification_nn.ipynb`, папка lab02_TensorFlow_v2, ячейки 11-23). Модель, масштаб и индексы
разбиения сохранены из запуска этого ноутбука (models/lab2_*). `train_lab_models.py` нужен
только для повторного обучения с нуля.
"""
from pathlib import Path

import numpy as np
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent
SMAP_NPZ = BASE_DIR / "data" / "smap.npz"
MODEL_PATH = BASE_DIR / "models" / "lab2_smap_classifier.keras"
ART_PATH = BASE_DIR / "models" / "lab2_artifacts.npz"   # масштаб признаков + индексы train/val/test

SEED, WINDOW, STRIDE, BLOCK = 42, 50, 10, 5000
GAP = WINDOW
STATS = ["mean", "std", "min", "max", "trend", "jump"]


def load_smap(path=SMAP_NPZ):
    z = np.load(path, allow_pickle=True)
    return z["Xte"], z["yte"], [str(c) for c in z["names"]]


def build_windows(Xte_raw, yte_raw):
    """Окна по 50 отсчётов внутри блоков по 5000, 6 статистик на канал (150 признаков)."""
    X_rows = pd.DataFrame(Xte_raw).ffill().bfill().to_numpy(np.float32)
    y_rows = np.asarray(yte_raw, dtype=int)
    feats, labels, groups, starts = [], [], [], []
    for g, a in enumerate(range(0, len(X_rows), BLOCK)):
        b = min(a + BLOCK, len(X_rows))
        a2, b2 = a + GAP, b - GAP
        if b2 - a2 < WINDOW:
            continue
        Xb, yb = X_rows[a2:b2], y_rows[a2:b2]
        st = np.arange(0, len(Xb) - WINDOW + 1, STRIDE)
        idx = st[:, None] + np.arange(WINDOW)[None, :]
        w = Xb[idx]
        jump = np.abs(np.diff(w, axis=1)).mean(1)
        F = np.concatenate([w.mean(1), w.std(1), w.min(1), w.max(1), w[:, -1] - w[:, 0], jump], axis=1)
        feats.append(F.astype(np.float32)); labels.append(yb[idx].max(1))
        groups.append(np.full(len(st), g)); starts.append(st + a2)
    return np.concatenate(feats), np.concatenate(labels), np.concatenate(groups), np.concatenate(starts)


def group_split(y, groups, X, seed=SEED):
    from sklearn.model_selection import StratifiedGroupKFold

    folds = [te for _, te in StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=seed).split(X, y, groups)]
    test_idx, val_idx = folds[0], folds[1]
    train_idx = np.setdiff1d(np.arange(len(y)), np.r_[test_idx, val_idx])
    return train_idx, val_idx, test_idx


def build_model(n_features):
    import keras
    from keras.layers import Dense, Dropout, Input
    from keras.models import Sequential

    model = Sequential([Input(shape=(n_features,)), Dense(64, activation="relu"), Dropout(0.3),
                        Dense(32, activation="relu"), Dropout(0.3), Dense(16, activation="relu"),
                        Dense(1, activation="sigmoid")])
    model.compile(optimizer="adam", loss="binary_crossentropy",
                  metrics=["accuracy", keras.metrics.Precision(name="precision"), keras.metrics.Recall(name="recall")])
    return model


def load_artifacts():
    z = np.load(ART_PATH)
    return {k: z[k] for k in z.files}


def standardize(X, art):
    return (X - art["mean"]) / art["scale"]


def events_found(y, flag, groups, starts, idx):
    """Сколько аномальных участков (внутри блоков) содержат хотя бы одну тревогу — как в ноутбуке ЛР2."""
    found = total = 0
    for g in np.unique(groups[idx]):
        m = idx[groups[idx] == g]
        order = np.argsort(starts[m])
        yt, alarm = y[m][order], flag[m][order]
        d = np.diff(np.r_[0, yt, 0])
        for a, b in zip(np.where(d == 1)[0], np.where(d == -1)[0]):
            total += 1
            found += int(alarm[a:b].any())
    return found, total
