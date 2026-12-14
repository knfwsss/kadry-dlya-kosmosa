"""Ядро дашборда для временных рядов: загрузка данных, инференс моделей ЛР4 и ЛР5, метрики.

Модели ЛР1–ЛР3 вынесены в отдельные модули: lab1_rul.py, lab2_smap.py, lab3_cnn.py.

Модуль не зависит от Streamlit, поэтому его можно импортировать и в Jupyter-ноутбуке.
"""
from __future__ import annotations

import io
import json
from pathlib import Path

import numpy as np
import pandas as pd
from numpy.lib.stride_tricks import sliding_window_view
from sklearn.preprocessing import MinMaxScaler

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
MODELS_DIR = BASE_DIR / "models"

# ---- Встроенные наборы данных ------------------------------------------------
DATASETS = {
    "XJTU-SPS: батарея/солнечная панель (ЛР4)": DATA_DIR / "xjtu_sps_processed.csv",
    "Flying Laptop: демо, синтетика (ЛР5)": DATA_DIR / "flying_laptop_demo.csv",
}

# Реальный тестовый файл ЛР5 (MGM01_test.parquet): положите его в data/ — он появится в списке наборов
LAB5_REAL_TEST = DATA_DIR / "MGM01_test.parquet"
if LAB5_REAL_TEST.exists():
    DATASETS["Flying Laptop: тест ЛР5 (реальные данные)"] = LAB5_REAL_TEST

# ---- ЛР4: LSTM-прогноз (XJTU-SPS) --------------------------------------------
LAB4_MODEL = MODELS_DIR / "lstm_telemetry_model.keras"
LAB4_FEATURES = ["U_SA", "I_SA", "P_SA"]
LAB4_WINDOW = 60          # длина входного окна из ЛР4
LAB4_TRAIN_RATIO = 0.80   # доля обучающей части (по ней обучался MinMaxScaler)

# ---- ЛР5: LSTM-автоэнкодер (Flying Laptop) -----------------------------------
LAB5_MODEL = MODELS_DIR / "lstm_autoencoder_anomaly.h5"
LAB5_SCALER = MODELS_DIR / "scaler.json"
LAB5_WINDOW = 30
LAB5_STRIDE = 5
LAB5_THRESHOLD = 0.49554112553596497  # 99-й перцентиль ошибки на валидации (ЛР5)

LABEL_COLUMNS = {"label", "anomaly", "is_anomaly", "anomaly_flag", "ae_anomaly_flag"}


# =============================================================================
# Загрузка данных
# =============================================================================
TIME_NAMES = {"time", "timestamp", "datetime", "date"}
GAP_SECONDS = 180  # как в ЛР5: разрыв больше 180 с начинает новый сегмент


def parse_telemetry(source, *, sniff: bool = False, parquet: bool = False) -> tuple[pd.DataFrame, pd.Series | None]:
    """Читает CSV и возвращает (числовые каналы, разметка аномалий или None).

    Первый столбец становится индексом-временем, если он разбирается как дата;
    иначе индекс — номер отсчёта. Столбцы label/anomaly… считаются истинной разметкой.
    """
    if parquet or str(source).lower().endswith(".parquet"):
        raw = pd.read_parquet(source)
    else:
        kw = dict(sep=None, engine="python") if sniff else {}
        raw = pd.read_csv(source, encoding="utf-8-sig", **kw)
    raw.columns = [str(c).strip() for c in raw.columns]

    index = pd.RangeIndex(len(raw), name="Номер отсчёта")
    named = [c for c in raw.columns if c.lower() in TIME_NAMES]
    first = named[0] if named else raw.columns[0]
    if not pd.api.types.is_numeric_dtype(raw[first]):
        parsed = pd.to_datetime(raw[first], errors="coerce")
        if parsed.notna().mean() >= 0.9:
            raw = raw.drop(columns=[first])
            order = np.argsort(parsed.to_numpy(), kind="stable")  # как в ЛР5: сортировка по времени
            raw, parsed = raw.iloc[order], parsed.iloc[order]
            index = pd.DatetimeIndex(parsed, name="Время")
    raw.index = index

    labels = None
    for col in list(raw.columns):
        if col.lower() in LABEL_COLUMNS:
            labels = pd.to_numeric(raw[col], errors="coerce").fillna(0).astype(int)
            raw = raw.drop(columns=[col])
            break

    num = raw.apply(pd.to_numeric, errors="coerce")
    num = num.loc[:, num.notna().any()]
    if num.empty:
        raise ValueError("В файле не найдено числовых столбцов.")
    return num, labels


def read_builtin(name: str):
    return parse_telemetry(DATASETS[name])


def read_uploaded(content: bytes, filename: str = ""):
    is_pq = filename.lower().endswith(".parquet")
    return parse_telemetry(io.BytesIO(content), sniff=not is_pq, parquet=is_pq)


# =============================================================================
# Вспомогательные функции
# =============================================================================
def downsample(df: pd.DataFrame, max_points: int) -> pd.DataFrame:
    """Равномерное прореживание для быстрой отрисовки длинных рядов."""
    if len(df) <= max_points:
        return df
    return df.iloc[:: int(np.ceil(len(df) / max_points))]


def extend_index(index: pd.Index, start: int, horizon: int) -> pd.Index:
    """Индекс для позиций start..start+horizon-1 (внутри ряда и за его концом)."""
    n = len(index)
    pos = np.arange(start, start + horizon)
    if isinstance(index, pd.DatetimeIndex):
        step = pd.Series(index).diff().median()
        if pd.isna(step):
            step = pd.Timedelta(seconds=1)
        vals = [index[p] if p < n else index[-1] + step * (p - n + 1) for p in pos]
        return pd.DatetimeIndex(vals)
    return pd.Index(pos)


def mae(y, p) -> float:
    return float(np.mean(np.abs(np.asarray(y) - np.asarray(p))))


def rmse(y, p) -> float:
    return float(np.sqrt(np.mean((np.asarray(y) - np.asarray(p)) ** 2)))


# =============================================================================
# ЛР4: прогнозирование
# =============================================================================
def load_keras(path):
    import tensorflow as tf

    return tf.keras.models.load_model(str(path), compile=False)


def make_lab4_scaler(values: np.ndarray) -> MinMaxScaler:
    """MinMaxScaler, обученный на первых 80 % ряда — как в ЛР4."""
    split = int(len(values) * LAB4_TRAIN_RATIO)
    return MinMaxScaler().fit(values[:split])


def lstm_recursive_forecast(model, scaler: MinMaxScaler, history: np.ndarray, horizon: int) -> np.ndarray:
    """Рекурсивный прогноз LSTM ЛР4: модель даёт следующий шаг сразу для 3 каналов,
    предсказание дописывается в окно и используется на следующем шаге."""
    buf = scaler.transform(history[-LAB4_WINDOW:]).astype(np.float32)
    out = []
    for _ in range(horizon):
        nxt = np.asarray(model(buf[None], training=False))[0]
        out.append(nxt)
        buf = np.vstack([buf[1:], nxt])
    return scaler.inverse_transform(np.array(out))


def baseline_forecast(kind: str, history: np.ndarray, horizon: int) -> np.ndarray:
    """Простые базовые модели для сравнения (history — одномерный массив)."""
    if kind == "naive":
        return np.full(horizon, history[-1], dtype=float)
    if kind == "ma":
        return np.full(horizon, float(np.mean(history[-15:])))
    if kind == "trend":
        h = history[-30:]
        slope, icpt = np.polyfit(np.arange(len(h)), h, 1)
        return slope * np.arange(len(h), len(h) + horizon) + icpt
    raise ValueError(kind)


# =============================================================================
# ЛР5: детекция аномалий
# =============================================================================
def load_ae_scaler():
    sc = json.load(open(LAB5_SCALER, encoding="utf-8"))
    cols = sc["columns"]
    return cols, np.array([sc["mean"][c] for c in cols]), np.array([sc["std"][c] for c in cols])


def segment_ids(index: pd.Index) -> np.ndarray:
    """Номера сегментов (как в ЛР5): новый сегмент после разрыва > GAP_SECONDS."""
    if not isinstance(index, pd.DatetimeIndex) or len(index) < 2:
        return np.zeros(len(index), dtype=int)
    gaps = pd.Series(index).diff().dt.total_seconds().to_numpy() > GAP_SECONDS
    return np.cumsum(gaps)


def ae_window_errors(model, df: pd.DataFrame, window: int = LAB5_WINDOW, stride: int = LAB5_STRIDE):
    """Ошибка реконструкции (MSE) окон, нарезанных ВНУТРИ сегментов, как в ЛР5.
    Стандартизация — по scaler.json из ЛР5. Возвращает (позиции начала окон, ошибки)."""
    cols, mu, sd = load_ae_scaler()
    z = ((df[cols].interpolate(limit_direction="both").to_numpy(float) - mu) / sd).astype(np.float32)
    seg = segment_ids(df.index)
    starts = []
    for sg in np.unique(seg):
        pos = np.where(seg == sg)[0]
        starts.extend(pos[0] + np.arange(0, len(pos) - window + 1, stride))
    starts = np.asarray(starts, dtype=int)
    if len(starts) == 0:
        raise ValueError(f"Нет ни одного окна из {window} подряд идущих измерений.")
    seq = sliding_window_view(z, (window, len(cols)))[:, 0][starts]
    rec = model.predict(seq, batch_size=256, verbose=0)
    return starts, np.mean((seq - rec) ** 2, axis=(1, 2))


def window_to_point_scores(n: int, starts: np.ndarray, err: np.ndarray, window: int = LAB5_WINDOW) -> np.ndarray:
    """Оценка точки = максимальная ошибка среди окон, которые её покрывают."""
    pts = np.zeros(n)
    for s, e in zip(starts, err):
        np.maximum(pts[s : s + window], e, out=pts[s : s + window])
    return pts


def zscore_scores(values: np.ndarray) -> np.ndarray:
    std = float(np.std(values))
    return np.abs(values - np.mean(values)) / (std if std > 1e-12 else 1.0)


def iforest_scores(df: pd.DataFrame, seed: int = 42) -> np.ndarray:
    """Isolation Forest по всем каналам сразу (стандартизованным)."""
    from sklearn.ensemble import IsolationForest

    x = df.interpolate(limit_direction="both").to_numpy(float)
    x = (x - x.mean(0)) / np.where(x.std(0) > 1e-12, x.std(0), 1.0)
    rng = np.random.default_rng(seed)
    fit_idx = rng.choice(len(x), size=min(len(x), 30000), replace=False)
    iso = IsolationForest(n_estimators=100, random_state=seed, n_jobs=-1).fit(x[fit_idx])
    return -iso.decision_function(x)


def flagged_to_events(flag: np.ndarray, score: np.ndarray, index: pd.Index) -> pd.DataFrame:
    """Склеивает подряд идущие аномальные точки в участки."""
    f = np.concatenate([[0], flag.astype(int), [0]])
    d = np.diff(f)
    st, en = np.where(d == 1)[0], np.where(d == -1)[0] - 1
    rows = [
        {
            "№": i + 1,
            "Начало": index[a],
            "Конец": index[b],
            "Точек": int(b - a + 1),
            "Макс. оценка": float(score[a : b + 1].max()),
        }
        for i, (a, b) in enumerate(zip(st, en))
    ]
    return pd.DataFrame(rows, columns=["№", "Начало", "Конец", "Точек", "Макс. оценка"])


def detection_metrics(true: np.ndarray, flag: np.ndarray) -> dict:
    """Точечные precision/recall/F1 и доля найденных истинных участков."""
    true, flag = true.astype(bool), flag.astype(bool)
    tp, fp, fn = int((true & flag).sum()), int((~true & flag).sum()), int((true & ~flag).sum())
    prec = tp / (tp + fp) if tp + fp else 0.0
    rec = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
    t = np.concatenate([[0], true.astype(int), [0]])
    s, e = np.where(np.diff(t) == 1)[0], np.where(np.diff(t) == -1)[0]
    found = sum(bool(flag[a:b].any()) for a, b in zip(s, e))
    return {"precision": prec, "recall": rec, "f1": f1, "tp": tp, "fp": fp, "fn": fn,
            "events_total": len(s), "events_found": found}
