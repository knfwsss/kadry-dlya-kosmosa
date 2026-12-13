"""Генерация синтетического демо-ряда для быстрой проверки автоэнкодера.

Основной набор для страницы «Аномалии» — реальный тестовый файл ЛР5 `data/MGM01_test.parquet`.
Этот скрипт нужен только для лёгкого демо без больших файлов: он создаёт синтетический ряд
из 6 каналов магнитометров MGM0/MGM1 (AYTM0M00..02, AYTM1M00..02) с орбитальной
периодичностью, шагом 120 с и шестью внедрёнными аномальными участками разных типов
(всплеск, сдвиг уровня, шум, провал, колебания, общий сдвиг).
Столбец `label` — истинная разметка. Результаты на синтетике не заменяют результаты ЛР5.
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd

BASE = Path(__file__).resolve().parent
sc = json.load(open(BASE / "models" / "scaler.json", encoding="utf-8"))
cols = sc["columns"]
mu = np.array([sc["mean"][c] for c in cols])
sd = np.array([sc["std"][c] for c in cols])

rng = np.random.default_rng(7)
n, period = 6000, 47            # 47 отсчётов * 120 с ≈ 94 мин (виток)
t = np.arange(n)
phase, amp = [0.3, 2.1, 4.0], [1.45, 1.0, 0.7]
base = 0.25 * np.stack([amp[k] * np.sin(2 * np.pi * t / period + phase[k]) for k in range(3)], 1)
z = np.concatenate([base, base * np.array([0.97, 1.0, 1.03])], 1) + rng.normal(0, 0.01, (n, 6))
label = np.zeros(n, dtype=int)

def inject(a, b, fn):
    fn(a, b)
    label[a:b] = 1

inject(700, 720, lambda a, b: z.__setitem__((slice(a, b), 0), z[a:b, 0] + 3.0))                 # всплеск MGM0-X
inject(1500, 1540, lambda a, b: z.__setitem__((slice(a, b), slice(3, 6)), z[a:b, 3:6] + 2.0))   # сдвиг уровня MGM1
inject(2300, 2312, lambda a, b: z.__setitem__((slice(a, b), 4), z[a:b, 4] + rng.normal(0, 2.0, b - a)))  # шум
inject(3600, 3625, lambda a, b: z.__setitem__((slice(a, b), 2), z[a:b, 2] - 3.5))               # провал MGM0-Z
inject(4800, 4830, lambda a, b: z.__setitem__((slice(a, b), 1), z[a:b, 1] + 2.5 * np.sin(np.arange(b - a))))  # колебания
inject(5400, 5415, lambda a, b: z.__setitem__((slice(a, b), slice(0, 6)), z[a:b, :] + 2.5))     # общий сдвиг

df = pd.DataFrame(z * sd + mu, columns=cols)
df.insert(0, "timestamp", pd.date_range("2021-06-01", periods=n, freq="120s"))
df["label"] = label
df.round({c: 5 for c in cols}).to_csv(BASE / "data" / "flying_laptop_demo.csv", index=False)
print("saved", df.shape, "аномальных точек:", int(label.sum()))
