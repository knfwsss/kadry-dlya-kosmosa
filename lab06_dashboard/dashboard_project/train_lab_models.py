"""Повторное обучение моделей ЛР1 и ЛР2 с нуля (необязательно: готовые веса лежат в models/).

Запуск:  python train_lab_models.py   (около минуты). Результат — файлы в models/.
Метрики печатаются рядом с эталонными значениями из ноутбуков.
"""
import os
import warnings

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
warnings.filterwarnings("ignore")
import numpy as np
from sklearn.metrics import average_precision_score, f1_score, precision_score, recall_score, roc_auc_score
from sklearn.preprocessing import StandardScaler

import lab1_rul as L1
import lab2_smap as L2


def train_lab1():
    cycles, lab = L1.load_labeled()
    xs, ys = L1.fit_scalers(lab)
    tr, te = lab[lab.cell_id.isin(L1.TRAIN_IDS)], lab[lab.cell_id == L1.TEST_ID]
    Xtr, Xte = (xs.transform(f[L1.FEATURE_COLS].to_numpy(float)) for f in (tr, te))
    ytr, yte = (f.rul.to_numpy(float).reshape(-1, 1) for f in (tr, te))
    net = L1.build_regressor(n_in=len(L1.FEATURE_COLS), h1=16, h2=None, seed=42, loss_name="mse")
    L1.train_network(net, Xtr, ys.transform(ytr), ytr, Xte, yte, ys, epochs=400, batch_size=32, lr=0.01,
                     momentum=0.0, verbose_every=10**9, seed=42)
    mae, rmse, r2 = L1.regression_scores(yte, L1.predict_cycles(net, Xte, ys))
    L1.save_weights(net, xs, ys)
    print(f"ЛР1: MAE {mae:.2f} / RMSE {rmse:.2f} / R2 {r2:.3f}   (ноутбук: 9.62 / 10.72 / 0.853)")


def train_lab2():
    import keras
    from imblearn.over_sampling import SMOTE
    from keras.callbacks import EarlyStopping

    Xte_raw, yte_raw, _ = L2.load_smap()
    X, y, groups, starts = L2.build_windows(Xte_raw, yte_raw)
    tr, va, te = L2.group_split(y, groups, X)
    sc = StandardScaler().fit(X[tr]); sc.scale_[sc.scale_ < 1e-8] = 1.0
    Xtr, Xva, Xt = (sc.transform(X[i]) for i in (tr, va, te))
    keras.utils.set_random_seed(L2.SEED)
    Xb, yb = SMOTE(random_state=L2.SEED).fit_resample(Xtr, y[tr])
    model = L2.build_model(X.shape[1])
    model.fit(Xb, yb, validation_data=(Xva, y[va]), epochs=100, batch_size=32, verbose=0,
              callbacks=[EarlyStopping(monitor="val_loss", patience=10, restore_best_weights=True)])
    p = model.predict(Xt, verbose=0).ravel(); pred = (p > 0.5).astype(int)
    model.save(L2.MODEL_PATH)
    np.savez(L2.ART_PATH, mean=sc.mean_, scale=sc.scale_, train_idx=tr, val_idx=va, test_idx=te)
    print(f"ЛР2: окон {len(y)}, test {len(te)} | ROC-AUC {roc_auc_score(y[te], p):.3f} PR-AUC {average_precision_score(y[te], p):.3f} "
          f"P {precision_score(y[te], pred):.3f} R {recall_score(y[te], pred):.3f} F1 {f1_score(y[te], pred):.3f}"
          "   (ноутбук: 0.733 / 0.377 / 0.207 / 0.567 / 0.303)")


if __name__ == "__main__":
    train_lab1()
    train_lab2()
