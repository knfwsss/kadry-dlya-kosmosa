"""ЛР1: регрессия остаточного ресурса батарей NASA (RUL) полносвязной сетью на NumPy.

Классы сети и обучение (DenseLayer, NeuralNetwork, train_network) взяты из ноутбука
ЛР1 (`lab3_regression_battery.ipynb`, ячейки 13-16) без изменений. Веса базовой сети
(16 нейронов, 400 эпох, сид 42) сохранены из ноутбука ЛР1 в models/lab1_rul_weights.npz;
масштаб признаков и RUL берётся из тех же данных (fit_scalers). `train_lab_models.py`
умеет переобучить сеть заново и даёт те же веса.
"""
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.preprocessing import StandardScaler

BASE_DIR = Path(__file__).resolve().parent
DATA_CSV = BASE_DIR / "data" / "discharge_cycles.csv"
WEIGHTS = BASE_DIR / "models" / "lab1_rul_weights.npz"

EOL_AH = 1.4
FEATURE_COLS = ["capacity", "discharge_duration", "v_mean", "v_min", "v_std", "v_end", "t_mean", "t_max", "t_rise"]
TRAIN_IDS = ["B0005", "B0006"]
TEST_ID = "B0018"

# ---- код из ноутбука ЛР1 (ячейки 13-16) ------------------------------------------------
# Гребенец. Функции потерь: значение и градиент по прогнозу

def mse_loss_and_grad(y_true, y_pred):
    '''MSE и dL/d y_pred. L = mean((y_pred - y_true)^2).'''
    err = y_pred - y_true  # ошибка по каждому объекту батча
    loss = np.mean(err ** 2)  # средний квадрат
    grad = (2.0 / y_true.shape[0]) * err  # производная среднего квадрата
    return loss, grad  # скаляр и матрица той же формы, что y_pred


def mae_loss_and_grad(y_true, y_pred):
    '''MAE и субградиент. L = mean(|y_pred - y_true|).'''
    err = y_pred - y_true  # ошибка
    loss = np.mean(np.abs(err))  # средний модуль
    grad = np.sign(err) / y_true.shape[0]  # sign(0)=0; делим на m, потому что loss — среднее
    return loss, grad  # скаляр и градиент


# Гребенец. Класс DenseLayer: один полносвязный слой

class DenseLayer:
    '''Z = A_prev @ W + b, затем ReLU или linear.

    Формы:
    - A_prev: (batch, n_in)
    - W: (n_in, n_out)
    - b: (1, n_out)
    - A: (batch, n_out)
    '''

    def __init__(self, n_in, n_out, activation="relu", seed=None):
        rng = np.random.default_rng(seed)  # свой генератор случайных чисел
        self.activation_name = activation  # relu на скрытых слоях, linear на выходе
        if activation == "relu":
            std = np.sqrt(2.0 / n_in)  # He-инициализация, чтобы ReLU не «умер» в начале
        elif activation == "linear":
            std = 0.01  # маленький выход: стартовый прогноз около 0 (среднее стандартизованного y)
        else:
            raise ValueError(f"Unknown activation: {activation}")  # опечатка в имени активации
        self.W = rng.normal(0.0, std, size=(n_in, n_out))  # случайные веса
        self.b = np.zeros((1, n_out))  # смещения с нуля
        self.v_W = np.zeros_like(self.W)  # скорость Momentum по W
        self.v_b = np.zeros_like(self.b)  # скорость Momentum по b
        self.A_prev = None  # вход слоя, нужен в backward
        self.Z = None  # линейная часть до активации
        self.A = None  # выход после активации
        self.dW = None  # последний градиент по W
        self.db = None  # последний градиент по b

    def forward(self, A_prev):
        '''Прямой проход одного слоя.'''
        self.A_prev = A_prev  # запоминаем вход
        self.Z = A_prev @ self.W + self.b  # линейное преобразование
        if self.activation_name == "relu":
            self.A = np.maximum(0.0, self.Z)  # ReLU
        else:
            self.A = self.Z  # linear: выход равен Z
        return self.A  # отдаём следующему слою

    def backward(self, dA):
        '''По dL/dA считаем dW, db и dL/dA_prev. Веса здесь ещё не меняем.'''
        if self.activation_name == "relu":
            dZ = dA * (self.Z > 0.0)  # производная ReLU: 0 или 1
        else:
            dZ = dA  # производная linear равна 1
        self.dW = self.A_prev.T @ dZ  # градиент по весам, форма (n_in, n_out)
        self.db = np.sum(dZ, axis=0, keepdims=True)  # градиент по смещениям
        return dZ @ self.W.T  # градиент по входу слоя — его получит предыдущий слой

    def update(self, lr, momentum=0.0, max_norm=5.0):
        '''Шаг SGD. Слишком длинный градиент обрезаем по норме, чтобы веса не стали inf.'''
        grad_norm = np.sqrt(np.sum(self.dW ** 2) + np.sum(self.db ** 2))  # длина градиента слоя
        if not np.isfinite(grad_norm):  # градиент уже не число — шаг пропускаем
            return
        if grad_norm > max_norm:  # обрезка: направление сохраняем, длину ограничиваем
            scale = max_norm / grad_norm
            self.dW = self.dW * scale
            self.db = self.db * scale
        self.v_W = momentum * self.v_W + self.dW  # инерция по весам
        self.v_b = momentum * self.v_b + self.db  # инерция по смещениям
        self.W -= lr * self.v_W  # обновление весов
        self.b -= lr * self.v_b  # обновление смещений


# Гребенец. Класс NeuralNetwork: несколько Dense-слоёв и выбранная функция потерь

class NeuralNetwork:
    '''Регрессионная сеть. loss_name = 'mse' или 'mae'.'''

    def __init__(self, layers, loss_name="mse"):
        self.layers = layers  # список слоёв от входа к выходу
        self.loss_name = loss_name  # какую функцию минимизируем

    def forward(self, X):
        '''Прямой проход. Возвращает прогноз формы (batch, 1) в масштабе обучения.'''
        A = X  # начинаем с признаков
        for layer in self.layers:  # слой за слоем
            A = layer.forward(A)  # выход текущего — вход следующего
        return A  # линейный выход

    def loss_and_grad(self, y_true, y_pred):
        '''Значение loss и dL/d y_pred для выбранной функции.'''
        if self.loss_name == "mse":
            return mse_loss_and_grad(y_true, y_pred)  # квадратичная ошибка
        if self.loss_name == "mae":
            return mae_loss_and_grad(y_true, y_pred)  # модуль ошибки
        raise ValueError(f"Unknown loss: {self.loss_name}")  # опечатка

    def loss(self, X, y_true):
        '''Только значение loss, без обновления весов.'''
        y_pred = self.forward(X)  # прогноз
        value, _ = self.loss_and_grad(y_true, y_pred)  # градиент здесь не нужен
        return value  # скаляр

    def backward_and_update(self, y_true, lr, momentum=0.0):
        '''Обратный проход от уже посчитанного forward и шаг по весам.'''
        y_pred = self.layers[-1].A  # выход последнего слоя после forward
        _, dA = self.loss_and_grad(y_true, y_pred)  # dL/d y_pred
        for layer in reversed(self.layers):  # от выхода к входу
            dA = layer.backward(dA)  # градиент для предыдущего слоя
            layer.update(lr, momentum)  # шаг SGD этого слоя


# Гребенец — сборка сети. Цыхоня — цикл обучения мини-батчами

def build_regressor(n_in, h1=16, h2=None, seed=42, loss_name="mse"):
    '''Сеть n_in → h1 (ReLU) → 1 (linear). Если задан h2, добавляется второй скрытый слой.'''
    layers = [DenseLayer(n_in, h1, activation="relu", seed=seed)]  # первый скрытый слой
    if h2 is None:  # архитектура из одного скрытого слоя
        layers.append(DenseLayer(h1, 1, activation="linear", seed=seed + 1))  # сразу выход
    else:
        layers.append(DenseLayer(h1, h2, activation="relu", seed=seed + 1))  # второй скрытый слой
        layers.append(DenseLayer(h2, 1, activation="linear", seed=seed + 2))  # линейный выход
    return NeuralNetwork(layers, loss_name=loss_name)  # готовая сеть


def predict_cycles(net, X, y_scaler):
    '''Прогноз сети → циклы RUL (обратная стандартизация).'''
    y_scaled = net.forward(X)  # сеть отвечает в масштабе StandardScaler
    return y_scaler.inverse_transform(y_scaled)  # возвращаем циклы


def regression_scores(y_true_cycles, y_pred_cycles):
    '''MAE, RMSE и R^2 в циклах.'''
    y_true = np.asarray(y_true_cycles).ravel()  # вектор истины
    y_pred = np.asarray(y_pred_cycles).ravel()  # вектор прогноза
    mae = mean_absolute_error(y_true, y_pred)  # средняя абсолютная ошибка
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))  # корень из среднего квадрата
    r2 = r2_score(y_true, y_pred)  # доля объяснённой дисперсии
    return mae, rmse, r2  # три числа


def train_network(
    net, X_tr, y_tr_s, y_tr, X_te, y_te, y_scaler,
    epochs=400, batch_size=32, lr=0.01, momentum=0.0,
    verbose_every=50, seed=42,
):
    '''Мини-батч SGD. В историю пишем MAE/RMSE уже в циклах.'''
    rng = np.random.default_rng(seed)  # генератор для перемешивания батчей
    n = X_tr.shape[0]  # число обучающих циклов
    history = {key: [] for key in ("loss_train", "mae_train", "rmse_train", "mae_test", "rmse_test")}  # кривые

    for epoch in range(epochs):  # проходы по всей выборке
        order = rng.permutation(n)  # новый порядок объектов каждую эпоху
        batch_losses = []  # loss по батчам этой эпохи
        for start in range(0, n, batch_size):  # режем эпоху на батчи
            batch = order[start:start + batch_size]  # индексы батча
            net.forward(X_tr[batch])  # прямой проход (заполняет кэш слоёв)
            batch_losses.append(net.loss(X_tr[batch], y_tr_s[batch]))  # loss на батче в масштабе y
            net.backward_and_update(y_tr_s[batch], lr=lr, momentum=momentum)  # градиент и шаг
        # loss() внутри цикла уже сделал второй forward; для метрик считаем ещё раз на всей выборке
        pred_tr = predict_cycles(net, X_tr, y_scaler)  # прогноз train в циклах
        pred_te = predict_cycles(net, X_te, y_scaler)  # прогноз test в циклах
        mae_tr, rmse_tr, _ = regression_scores(y_tr, pred_tr)  # метрики обучения
        mae_te, rmse_te, _ = regression_scores(y_te, pred_te)  # метрики теста
        history["loss_train"].append(float(np.mean(batch_losses)))  # средний loss эпохи (масштаб y)
        history["mae_train"].append(mae_tr)  # MAE train, циклы
        history["rmse_train"].append(rmse_tr)  # RMSE train, циклы
        history["mae_test"].append(mae_te)  # MAE test, циклы
        history["rmse_test"].append(rmse_te)  # RMSE test, циклы
        if verbose_every and (epoch + 1) % verbose_every == 0:  # редкий лог
            print(
                f"epoch {epoch + 1:4d} | loss {history['loss_train'][-1]:.4f} | "
                f"MAE train/test {mae_tr:.2f}/{mae_te:.2f} | RMSE test {rmse_te:.2f}"
            )
        if not np.isfinite(history["loss_train"][-1]) or not np.isfinite(history["mae_test"][-1]):
            print(f"Обучение остановлено на эпохе {epoch + 1}: loss или метрика перестали быть числом.")
            break  # дальше сравнивать нечего
    return history  # словарь кривых


# ---- подготовка данных (ячейки 6, 9, 11 ноутбука) -----------------------------------------
def load_labeled(csv_path=DATA_CSV):
    """Таблица циклов с меткой RUL: циклы до падения ёмкости до 1.4 А·ч."""
    df = pd.read_csv(csv_path).sort_values(["cell_id", "cycle_index"]).reset_index(drop=True)
    parts = []
    for _, group in df.groupby("cell_id"):
        g = group.sort_values("cycle_index").copy()
        hit = g.loc[g["capacity"] <= EOL_AH, "cycle_index"]
        g["reached_eol"] = int(len(hit) > 0)
        g["eol_cycle"] = int(hit.iloc[0]) if len(hit) else int(g["cycle_index"].max())
        g["rul"] = g["eol_cycle"] - g["cycle_index"]
        parts.append(g)
    cycles = pd.concat(parts, ignore_index=True)
    labeled = cycles[(cycles["reached_eol"] == 1) & (cycles["cycle_index"] <= cycles["eol_cycle"])].copy()
    return cycles, labeled


def fit_scalers(labeled):
    train = labeled[labeled["cell_id"].isin(TRAIN_IDS)]
    xs = StandardScaler().fit(train[FEATURE_COLS].to_numpy(float))
    ys = StandardScaler().fit(train["rul"].to_numpy(float).reshape(-1, 1))
    return xs, ys


def save_weights(net, xs, ys, path=WEIGHTS):
    arrays = {"x_mean": xs.mean_, "x_scale": xs.scale_, "y_mean": ys.mean_, "y_scale": ys.scale_}
    for i, layer in enumerate(net.layers):
        arrays[f"W{i}"], arrays[f"b{i}"] = layer.W, layer.b
    np.savez(path, **arrays)


def load_model(path=WEIGHTS):
    """Возвращает функцию predict(df_cycles) -> RUL в циклах."""
    z = np.load(path)
    n_layers = len([k for k in z.files if k.startswith("W")])

    def predict(frame):
        x = (frame[FEATURE_COLS].to_numpy(float) - z["x_mean"]) / z["x_scale"]
        for i in range(n_layers):
            x = x @ z[f"W{i}"] + z[f"b{i}"]
            if i < n_layers - 1:
                x = np.maximum(0.0, x)
        return (x * z["y_scale"] + z["y_mean"]).ravel()

    return predict
