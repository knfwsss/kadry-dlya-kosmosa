"""Дашборд анализа телеметрии спутника (ЛР №6).

Страницы: Обзор, Прогнозы (LSTM, ЛР4) · Аномалии (LSTM-автоэнкодер, ЛР5), Батареи (ЛР1),
Классификация SMAP (ЛР2), Снимки (ЛР3), Настройки.
Запуск:  streamlit run app.py
"""
import json
import re
from datetime import datetime

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

import lab1_rul
import lab2_smap
import lab3_cnn
import telemetry_core as core

st.set_page_config(
    page_title="Анализ телеметрии спутника",
        layout="wide",
    initial_sidebar_state="expanded",
)

# =============================================================================
# Кэширование (st.cache_data - данные, st.cache_resource - тяжёлые объекты-модели)
# =============================================================================
@st.cache_data(show_spinner="Загрузка данных…")
def load_builtin(name: str):
    return core.read_builtin(name)


@st.cache_data(show_spinner="Чтение CSV…")
def load_uploaded(content: bytes, filename: str):
    return core.read_uploaded(content, filename)


@st.cache_resource(show_spinner="Загрузка модели…")
def get_model(path: str):
    return core.load_keras(path)


@st.cache_data
def read_csv_file(name: str, **kw) -> pd.DataFrame:
    return pd.read_csv(core.DATA_DIR / name, encoding="utf-8-sig", **kw)


@st.cache_data
def read_lab12_metrics() -> dict:
    return json.load(open(core.DATA_DIR / "lab12_metrics.json", encoding="utf-8"))


@st.cache_data
def read_lab5_results() -> dict:
    return json.load(open(core.DATA_DIR / "lab5_results.json", encoding="utf-8"))


@st.cache_data(show_spinner="Считаю RUL по циклам…")
def lab1_cycles() -> pd.DataFrame:
    cycles, _ = lab1_rul.load_labeled()
    cycles = cycles.copy()
    cycles["rul_pred"] = lab1_rul.load_model()(cycles)
    return cycles


@st.cache_data(show_spinner="Строю окна SMAP (150 признаков)…")
def lab2_windows():
    Xte, yte, _ = lab2_smap.load_smap()
    return lab2_smap.build_windows(Xte, yte)


@st.cache_data(show_spinner="Классификатор считает вероятности…")
def lab2_proba() -> np.ndarray:
    X, *_ = lab2_windows()
    art = lab2_smap.load_artifacts()
    model = get_model(str(lab2_smap.MODEL_PATH))
    return model.predict(lab2_smap.standardize(X, art), batch_size=2048, verbose=0).ravel()


@st.cache_data(show_spinner="LSTM-автоэнкодер считает ошибки реконструкции…")
def ae_scores(_df: pd.DataFrame, key: str):
    model = get_model(str(core.LAB5_MODEL))
    starts, err = core.ae_window_errors(model, _df)
    return starts, err


# =============================================================================
# Настройки отображения (хранятся в session_state и действуют на всех страницах)
# =============================================================================
DEFAULTS = {"theme": "Светлая", "color": "#1f77b4", "grid": True, "animate": False, "max_points": 5000}
for k, v in DEFAULTS.items():
    st.session_state.setdefault(k, v)

THEMES = {"Светлая": "plotly_white", "Тёмная": "plotly_dark", "Системная": "plotly"}
TEMPLATE = THEMES[st.session_state.theme]
ACCENT = st.session_state.color
PALETTE = [ACCENT] + [c for c in px.colors.qualitative.Plotly if c.lower() != ACCENT.lower()]


def style(fig: go.Figure, title: str, height: int = 480, xtitle: str | None = None, ytitle: str = "Значение"):
    fig.update_layout(
        title=title, height=height, template=TEMPLATE, hovermode="x unified",
        margin=dict(l=10, r=10, t=60, b=10),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
    )
    fig.update_xaxes(showgrid=st.session_state.grid)
    fig.update_yaxes(showgrid=st.session_state.grid)
    if xtitle:
        fig.update_xaxes(title_text=xtitle)
    if ytitle:
        fig.update_yaxes(title_text=ytitle)
    if st.session_state.animate:
        fig.update_layout(transition=dict(duration=500, easing="cubic-in-out"))
    # ничего не возвращаем: иначе «магия» Streamlit нарисует фигуру второй раз


def show(fig: go.Figure, key: str):
    """st.plotly_chart с уникальным осмысленным ключом (на странице несколько графиков)
    и поддержкой старых и новых версий Streamlit."""
    try:
        st.plotly_chart(fig, width="stretch", key=key)
    except TypeError:
        st.plotly_chart(fig, use_container_width=True, key=key)


def table(df, **kw):
    try:
        st.dataframe(df, width="stretch", **kw)
    except TypeError:
        st.dataframe(df, use_container_width=True, **kw)


def fmt_period(index: pd.Index) -> str:
    if isinstance(index, pd.DatetimeIndex):
        return f"{index[0]:%d.%m.%Y} - {index[-1]:%d.%m.%Y}"
    return f"{index[0]:,} - {index[-1]:,}".replace(",", " ")


# =============================================================================
# Боковая панель: навигация и данные
# =============================================================================
st.title("Анализ телеметрии спутника")

st.sidebar.title("Навигация")
page = st.sidebar.radio("Выберите страницу:", ["Обзор", "Прогнозы", "Аномалии", "Батареи (ЛР1)", "Классификация SMAP (ЛР2)", "Снимки (ЛР3)", "Настройки"])

st.sidebar.markdown("---")
st.sidebar.subheader("Данные")
uploaded = st.sidebar.file_uploader("Загрузите CSV или Parquet с телеметрией", type=["csv", "parquet"],
                                    help="Столбец времени (time или первый столбец), остальные - числовые каналы. "
                                         "Столбец label, anomaly или ae_anomaly_flag (0/1) считается разметкой.")
df, labels, source_name = None, None, ""
try:
    if uploaded is not None:
        df, labels = load_uploaded(uploaded.getvalue(), uploaded.name)
        source_name = f"Загруженный файл: {uploaded.name}"
        st.sidebar.success(f"Загружено {len(df):,} строк, {df.shape[1]} каналов")
    else:
        source_name = st.sidebar.selectbox("Набор данных", list(core.DATASETS))
        df, labels = load_builtin(source_name)
        st.sidebar.caption(f"{len(df):,} строк · {df.shape[1]} каналов"
                           + (" · есть разметка аномалий" if labels is not None else ""))
except Exception as exc:  # noqa: BLE001 - показываем понятное сообщение пользователю
    st.sidebar.error(f"Не удалось прочитать данные: {exc}")

st.markdown("---")

if df is None:
    st.warning("Данные не загружены. Выберите набор данных или загрузите файл в боковой панели.")
    st.stop()

n = len(df)
step_name = df.index.name or "Номер отсчёта"


# =============================================================================
# Страница 1. Обзор
# =============================================================================
if page == "Обзор":
    st.header("Обзор телеметрии")

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Всего записей", f"{n:,}")
    c2.metric("Количество каналов", df.shape[1])
    c3.metric("Период данных" + ("" if isinstance(df.index, pd.DatetimeIndex) else " (отсчёты)"), fmt_period(df.index))
    c4.metric("Пропуски", f"{int(df.isna().sum().sum()):,}")
    st.caption(f"Источник: **{source_name}**")

    st.markdown("---")
    tab_ts, tab_hist, tab_corr = st.tabs(["Временной ряд", "Распределение", "Корреляции"])

    with tab_ts:
        a, b = st.columns([3, 1])
        channels = a.multiselect("Каналы:", list(df.columns), default=[df.columns[0]])
        normalize = b.checkbox("Нормировать (min–max)", value=False, help="Удобно для сравнения каналов с разным масштабом")
        lo, hi = st.slider("Диапазон отсчётов:", 0, n, (0, n), key="ov_range")
        if not channels:
            st.info("Выберите хотя бы один канал.")
        elif hi - lo < 2:
            st.info("Выберите диапазон шире.")
        else:
            view = df[channels].iloc[lo:hi]
            if normalize:
                view = (view - view.min()) / (view.max() - view.min()).replace(0, 1)
            d = core.downsample(view, st.session_state.max_points)
            fig = go.Figure()
            for i, ch in enumerate(channels):
                fig.add_trace(go.Scatter(x=d.index, y=d[ch], mode="lines", name=ch,
                                         line=dict(color=PALETTE[i % len(PALETTE)], width=1.4)))
            style(fig, f"Временной ряд: {', '.join(channels)}", xtitle=step_name,
                  ytitle="Нормированное значение" if normalize else "Значение")
            show(fig, "ov_ts")
            if len(view) > len(d):
                st.caption(f"Для скорости показано {len(d):,} из {len(view):,} точек (настраивается на странице «Настройки»).")
            st.subheader("Описательные статистики")
            table(df[channels].iloc[lo:hi].describe().T)

    with tab_hist:
        ch = st.selectbox("Канал:", df.columns, key="hist_ch")
        fig = px.histogram(df, x=ch, nbins=60, color_discrete_sequence=[ACCENT])
        style(fig, f"Распределение значений: {ch}", height=420, xtitle=ch, ytitle="Частота")
        fig.update_layout(hovermode="closest")
        show(fig, "ov_hist")

    with tab_corr:
        if df.shape[1] < 2:
            st.info("Для корреляций нужно минимум два канала.")
        else:
            corr = df.corr()
            fig = px.imshow(corr, text_auto=".2f", zmin=-1, zmax=1, color_continuous_scale="RdBu_r", aspect="auto")
            style(fig, "Матрица корреляций Пирсона", height=480, ytitle="")
            fig.update_layout(hovermode="closest")
            show(fig, "ov_corr")

    st.markdown("---")
    st.subheader("Качество моделей из ЛР №1–5")
    t1, t2, t3, t4, t5 = st.tabs(["ЛР1: RUL батарей", "ЛР2: SMAP", "ЛР3: снимки", "ЛР4: прогноз", "ЛР5: аномалии"])
    m12 = read_lab12_metrics()
    with t1:
        r1 = m12["lab1"]
        k = st.columns(3)
        k[0].metric("MAE, циклов", f"{r1['mae']:.2f}")
        k[1].metric("RMSE, циклов", f"{r1['rmse']:.2f}")
        k[2].metric("R²", f"{r1['r2']:.3f}")
        st.caption(f"Полносвязная сеть на NumPy, тестовая батарея {r1['test_battery']} (обучение на B0005 и B0006).")
    with t2:
        r2 = m12["lab2"]
        k = st.columns(5)
        k[0].metric("Precision", f"{r2['precision']:.3f}")
        k[1].metric("Recall", f"{r2['recall']:.3f}")
        k[2].metric("F1", f"{r2['f1']:.3f}")
        k[3].metric("ROC-AUC", f"{r2['roc_auc']:.3f}")
        k[4].metric("Найдено участков", f"{r2['events_found']} из {r2['events_total']}")
        st.caption(f"Классификатор окон SMAP, test: {r2['test_windows']:,} окон, порог 0.5, разбиение целыми блоками.")
    with t3:
        rep = core.DATA_DIR.joinpath("lab3_report.txt").read_text(encoding="utf-8")
        acc = re.search(r"Test accuracy:\s*([\d.]+)", rep)
        k = st.columns(2)
        k[0].metric("Accuracy (test)", f"{float(acc.group(1)):.3f}" if acc else "—")
        k[1].metric("Классов", 10)
        st.caption("CNN для снимков EuroSAT 64x64. Метрики по классам есть на странице «Снимки (ЛР3)».")
    with t4:
        table(read_csv_file("lab4_forecast_metrics.csv").rename(columns={"Параметр": "Канал"}).round(4))
        st.caption("LSTM-прогноз на шаг вперёд, XJTU-SPS, тестовая выборка.")
    with t5:
        r5 = read_lab5_results()["lstm"]
        k1, k2, k3, k4 = st.columns(4)
        k1.metric("Precision", f"{r5['precision']:.3f}")
        k2.metric("Recall", f"{r5['recall']:.3f}")
        k3.metric("F1", f"{r5['f1']:.3f}")
        k4.metric("ROC-AUC", f"{r5['roc_auc']:.3f}")
        st.caption(f"LSTM-автоэнкодер, Flying Laptop. Порог {r5['threshold']:.4f} (99-й перцентиль валидации); найдено участков {r5['events_found']} из {r5['events_total']}.")


# =============================================================================
# Страница 2. Прогнозы
# =============================================================================
elif page == "Прогнозы":
    st.header("Прогнозы временных рядов")
    tab_fc, tab_q = st.tabs(["Прогноз на горизонт", "Качество модели ЛР4 на тесте"])

    # ------------------------------------------------------------------ прогноз
    with tab_fc:
        has_lstm_cols = all(c in df.columns for c in core.LAB4_FEATURES)
        MODEL_LABELS = {
            "lstm": "LSTM (ЛР4)",
            "naive": "Наивный (последнее значение)",
            "ma": "Скользящее среднее (15)",
            "trend": "Линейный тренд (30)",
        }
        a, b = st.columns(2)
        channel = a.selectbox("Канал:", df.columns, key="fc_channel")
        lstm_ok = has_lstm_cols and channel in core.LAB4_FEATURES and core.LAB4_MODEL.exists()
        options = list(MODEL_LABELS) if lstm_ok else ["naive", "ma", "trend"]
        chosen = b.multiselect("Модели:", options, default=options[:2] if lstm_ok else options[:1],
                               format_func=MODEL_LABELS.get, key="fc_models")
        if not lstm_ok:
            st.info("LSTM из ЛР4 обучена на каналах U_SA, I_SA, P_SA (XJTU-SPS). Для других данных и каналов "
                    "доступны только базовые модели.")

        c1, c2, c3 = st.columns(3)
        horizon = c1.slider("Горизонт прогноза (шагов):", 1, 100, 24, key="fc_h")
        hist_len = c2.slider("Показать историю (отсчётов):", 50, 1000, 200, step=50, key="fc_hist")
        default_t0 = int(n * core.LAB4_TRAIN_RATIO) + 1000 if has_lstm_cols else max(core.LAB4_WINDOW, n - 200)
        default_t0 = int(np.clip(default_t0, core.LAB4_WINDOW, n))
        t0 = c3.slider("Начало прогноза (отсчёт):", core.LAB4_WINDOW, n, default_t0, key="fc_t0",
                       help="Прогноз строится по истории до этого отсчёта. Правее 80 % ряда начинается тестовая часть ЛР4. "
                            "Если дальше есть фактические значения, прогноз сравнивается с ними.")

        run_key = (source_name, channel, tuple(chosen), horizon, hist_len, t0)
        if st.button("Выполнить прогноз", type="primary", key="fc_run"):
            if not chosen:
                st.warning("Выберите хотя бы одну модель.")
            else:
                with st.spinner("Выполняется прогнозирование…"):
                    series = df[channel].to_numpy(float)
                    preds = {}
                    for m in chosen:
                        if m == "lstm":
                            vals = df[core.LAB4_FEATURES].to_numpy(float)
                            scaler = core.make_lab4_scaler(vals)
                            full = core.lstm_recursive_forecast(get_model(str(core.LAB4_MODEL)), scaler, vals[:t0], horizon)
                            preds[m] = full[:, core.LAB4_FEATURES.index(channel)]
                        else:
                            preds[m] = core.baseline_forecast(m, series[:t0], horizon)
                    st.session_state["fc_result"] = {"key": run_key, "preds": preds}

        res = st.session_state.get("fc_result")
        if res is None or res["key"] != run_key:
            st.info("Выберите параметры и нажмите **«Выполнить прогноз»**.")
        else:
            series = df[channel].to_numpy(float)
            preds = res["preds"]
            n_fact = max(0, min(horizon, n - t0))
            fidx = core.extend_index(df.index, t0, horizon)
            lo = max(0, t0 - hist_len)

            fig = go.Figure()
            fig.add_trace(go.Scatter(x=df.index[lo:t0], y=series[lo:t0], mode="lines", name="История",
                                     line=dict(color=PALETTE[0], width=2)))
            if n_fact:
                fig.add_trace(go.Scatter(x=fidx[:n_fact], y=series[t0 : t0 + n_fact], mode="lines", name="Факт",
                                         line=dict(color="#2ca02c", width=3)))
            colors = ["#ff7f0e", "#9467bd", "#d62728", "#8c564b"]
            for i, (m, p) in enumerate(preds.items()):
                fig.add_trace(go.Scatter(x=fidx, y=p, mode="lines+markers", name=f"Прогноз: {MODEL_LABELS[m]}",
                                         line=dict(color=colors[i % 4], width=2, dash="dash"), marker=dict(size=4)))
            fig.add_vline(x=df.index[t0 - 1], line_dash="dot", line_color="gray")
            style(fig, f"Прогноз {channel} на {horizon} шагов", xtitle=step_name)
            show(fig, "fc_main")

            if n_fact:
                rows = [{"Модель": MODEL_LABELS[m], "MAE": core.mae(series[t0 : t0 + n_fact], p[:n_fact]),
                         "RMSE": core.rmse(series[t0 : t0 + n_fact], p[:n_fact])} for m, p in preds.items()]
                mt = pd.DataFrame(rows).sort_values("RMSE")
                best = mt.iloc[0]
                k1, k2, k3 = st.columns(3)
                k1.metric("Лучшая модель (по RMSE)", best["Модель"].split(" (")[0])
                k2.metric("MAE", f"{best['MAE']:.4g}")
                k3.metric("RMSE", f"{best['RMSE']:.4g}")
                cl, cr = st.columns([3, 2])
                with cl:
                    table(mt.set_index("Модель").style.format("{:.4g}"))
                with cr:
                    fb = px.bar(mt.melt(id_vars="Модель", var_name="Метрика", value_name="Значение"),
                                x="Модель", y="Значение", color="Метрика", barmode="group")
                    style(fb, "Ошибка на горизонте (меньше - лучше)", height=340, ytitle="")
                    fb.update_layout(hovermode="closest", legend=dict(orientation="h", y=-0.25, x=0, title_text=""))
                    show(fb, "fc_bar")
                if n_fact < horizon:
                    st.caption(f"Факт известен только для {n_fact} из {horizon} шагов - метрики по ним.")
            else:
                st.info("После точки прогноза нет фактических данных, поэтому метрики не считаются.")
            if "lstm" in preds:
                st.caption("LSTM прогнозирует рекурсивно: каждое предсказание добавляется в окно из 60 отсчётов, "
                           "поэтому ошибка растёт с горизонтом.")

    # ------------------------------------------------------- результаты ЛР4
    with tab_q:
        pred = read_csv_file("lab4_test_predictions.csv")
        ch = st.selectbox("Канал:", core.LAB4_FEATURES, key="q_ch")
        m = len(pred)
        lo, hi = st.slider("Диапазон тестовой выборки:", 0, m, (0, min(m, 3000)), key="q_rng")
        seg = pred.iloc[lo:hi]
        y, p = seg[f"{ch}_actual"], seg[f"{ch}_predicted"]
        k1, k2, k3 = st.columns(3)
        k1.metric("MAE (диапазон)", f"{core.mae(y, p):.4g}")
        k2.metric("RMSE (диапазон)", f"{core.rmse(y, p):.4g}")
        full = read_csv_file("lab4_forecast_metrics.csv").set_index("Параметр").loc[ch]
        k3.metric("RMSE (весь тест, ЛР4)", f"{full['RMSE']:.4g}")
        d = core.downsample(seg, st.session_state.max_points)
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=d.index, y=d[f"{ch}_actual"], mode="lines", name="Факт", line=dict(color=PALETTE[0], width=1.6)))
        fig.add_trace(go.Scatter(x=d.index, y=d[f"{ch}_predicted"], mode="lines", name="LSTM (1 шаг)",
                                 line=dict(color="#ff7f0e", width=1.4, dash="dash")))
        style(fig, f"Одношаговый прогноз LSTM на тестовой выборке: {ch}", xtitle="Номер шага тестовой выборки")
        show(fig, "q_series")
        fr = px.histogram(x=y - p, nbins=60, color_discrete_sequence=[ACCENT])
        style(fr, "Распределение ошибок (факт − прогноз)", height=320, xtitle="Ошибка", ytitle="Частота")
        fr.update_layout(hovermode="closest")
        show(fr, "q_resid")


# =============================================================================
# Страница 3. Аномалии
# =============================================================================
elif page == "Аномалии":
    st.header("Детекция аномалий")
    tab_live, tab_lab5 = st.tabs(["Детекция на данных", "Результаты ЛР5 (тест Flying Laptop)"])

    # ------------------------------------------------------- детекция «вживую»
    with tab_live:
        ae_cols, _, _ = core.load_ae_scaler()
        ae_ok = all(c in df.columns for c in ae_cols) and core.LAB5_MODEL.exists()
        METHODS = ["LSTM-AE (ЛР5)", "Isolation Forest", "z-score"] if ae_ok else ["Isolation Forest", "z-score"]

        a, b, c = st.columns(3)
        channel = a.selectbox("Канал для отображения:", df.columns, key="an_channel")
        method = b.selectbox("Метод:", METHODS, key="an_method")
        pct = c.slider("Порог (процентиль):", 90.0, 99.9, 95.0, step=0.1, key="an_pct")
        use_lab_thr = False
        if method.startswith("LSTM"):
            use_lab_thr = st.checkbox(f"Использовать фиксированный порог из ЛР5 ({core.LAB5_THRESHOLD:.4f})", value=True,
                                      help="Иначе порог берётся как выбранный процентиль ошибок на текущих данных.")
        if not ae_ok:
            st.info("Автоэнкодер из ЛР5 принимает 6 каналов магнитометров (AYTM0M00-02, AYTM1M00-02). "
                    "Для текущих данных доступны Isolation Forest и z-score.")
        elif method.startswith("LSTM"):
            st.caption("Ошибка окна (30 отсчётов, шаг 5) присваивается покрытым точкам по максимуму. Точка считается аномальной, если оценка выше порога.")

        det_key = (source_name, n, method, pct, use_lab_thr, channel if method == "z-score" else "")
        if st.button("Найти аномалии", type="primary", key="an_run"):
            with st.spinner("Поиск аномалий…"):
                win = None
                if method.startswith("LSTM"):
                    starts, werr = ae_scores(df, f"{source_name}|{n}")
                    score = core.window_to_point_scores(n, starts, werr)
                    thr = core.LAB5_THRESHOLD if use_lab_thr else float(np.percentile(werr, pct))
                    score_name = "MSE реконструкции"
                    win = (starts, werr)
                elif method == "Isolation Forest":
                    score = core.iforest_scores(df)
                    thr, score_name = float(np.percentile(score, pct)), "Anomaly score (IF)"
                else:
                    score = core.zscore_scores(df[channel].to_numpy(float))
                    thr, score_name = float(np.percentile(score, pct)), "|z-score|"
                st.session_state["an_result"] = {"key": det_key, "score": score, "thr": thr, "score_name": score_name, "win": win}

        res = st.session_state.get("an_result")
        if res is None or res["key"] != det_key:
            st.info("Выберите метод, порог и нажмите **«Найти аномалии»**.")
        else:
            score, thr, score_name, win = res["score"], res["thr"], res["score_name"], res["win"]
            flag = score > thr
            values = df[channel].to_numpy(float)
            events = core.flagged_to_events(flag, score, df.index)

            k = st.columns(4)
            k[0].metric("Аномальных точек", f"{int(flag.sum()):,}", f"{flag.mean() * 100:.2f}% ряда", delta_color="off")
            k[1].metric("Участков", len(events))
            k[2].metric("Порог", f"{thr:.4g}")
            k[3].metric("Макс. оценка", f"{score.max():.4g}")
            if labels is not None:
                dp = core.detection_metrics(labels.to_numpy(), flag)  # по точкам: участки
                if win is not None:  # как в ЛР5: окно аномально, если в нём есть аномальная точка
                    starts_w, werr_w = win
                    wl = np.array([labels.to_numpy()[a : a + core.LAB5_WINDOW].max() for a in starts_w])
                    dm, lvl = core.detection_metrics(wl, werr_w > thr), "окна"
                else:
                    dm, lvl = dp, "точки"
                q = st.columns(4)
                q[0].metric(f"Precision ({lvl})", f"{dm['precision']:.3f}")
                q[1].metric(f"Recall ({lvl})", f"{dm['recall']:.3f}")
                q[2].metric(f"F1 ({lvl})", f"{dm['f1']:.3f}")
                q[3].metric("Найдено участков", f"{dp['events_found']} из {dp['events_total']}")

            fig = make_subplots(rows=2, cols=1, shared_xaxes=True, row_heights=[0.65, 0.35], vertical_spacing=0.06)
            d = core.downsample(df[[channel]], st.session_state.max_points)
            fig.add_trace(go.Scatter(x=d.index, y=d[channel], mode="lines", name="Данные",
                                     line=dict(color=PALETTE[0], width=1.2)), row=1, col=1)
            fi = np.where(flag)[0]
            fi = fi[:: max(1, len(fi) // 4000)]
            fig.add_trace(go.Scatter(x=df.index[fi], y=values[fi], mode="markers", name="Аномалии",
                                     marker=dict(color="red", size=7, symbol="x")), row=1, col=1)
            if labels is not None:
                t = labels.to_numpy().astype(int)
                s_, e_ = np.where(np.diff(np.concatenate([[0], t, [0]])) == 1)[0], np.where(np.diff(np.concatenate([[0], t, [0]])) == -1)[0]
                for a_, b_ in list(zip(s_, e_))[:150]:
                    fig.add_vrect(x0=df.index[a_], x1=df.index[b_ - 1], fillcolor="green", opacity=0.18, line_width=0, row=1, col=1)
                fig.add_trace(go.Scatter(x=[None], y=[None], mode="markers", name="Истинная разметка",
                                         marker=dict(color="green", size=10, symbol="square", opacity=0.4)), row=1, col=1)
            ds = pd.Series(score, index=df.index).iloc[:: max(1, n // st.session_state.max_points)]
            fig.add_trace(go.Scatter(x=ds.index, y=ds.values, mode="lines", name=score_name,
                                     line=dict(color="#7f7f7f", width=1)), row=2, col=1)
            fig.add_hline(y=thr, line_dash="dash", line_color="red", row=2, col=1,
                          annotation_text=f"порог {thr:.4g}", annotation_position="top left")
            style(fig, f"Аномалии в {channel} - {method}", height=620)
            fig.update_yaxes(title_text="Значение", row=1, col=1)
            fig.update_yaxes(title_text=score_name, row=2, col=1)
            fig.update_xaxes(title_text=step_name, row=2, col=1)
            show(fig, "an_main")

            st.subheader(f"Найдено аномальных участков: {len(events)}")
            if events.empty:
                st.info("Аномалий при таком пороге не найдено. Уменьшите процентиль.")
            else:
                table(events.style.format({"Макс. оценка": "{:.4g}"}), hide_index=True)
                ev_csv = events.to_csv(index=False).encode("utf-8-sig")
                pt = pd.DataFrame({step_name: df.index[flag], channel: values[flag], score_name: score[flag]})
                d1, d2 = st.columns(2)
                d1.download_button("Скачать таблицу участков", ev_csv, "anomaly_events.csv", "text/csv")
                d2.download_button("Скачать все аномальные точки", pt.to_csv(index=False).encode("utf-8-sig"),
                                   "anomaly_points.csv", "text/csv")

    # ------------------------------------------------- готовые результаты ЛР5
    with tab_lab5:
        te = read_csv_file("lab5_test_window_errors.csv", parse_dates=["time"])
        res5 = read_lab5_results()
        thr5 = st.slider("Порог ошибки реконструкции:", 0.05, 1.5, float(round(core.LAB5_THRESHOLD, 3)), step=0.005, key="thr5",
                         help="В ЛР5 порог равен 0.4955 (99-й перцентиль ошибок на валидации).")
        flag5 = (te["error"] > thr5).to_numpy()
        act = te["actual"].to_numpy().astype(bool)
        tp, fp, fn, tn = int((flag5 & act).sum()), int((flag5 & ~act).sum()), int((~flag5 & act).sum()), int((~flag5 & ~act).sum())
        pr = tp / (tp + fp) if tp + fp else 0.0
        rc = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * pr * rc / (pr + rc) if pr + rc else 0.0
        ev = te[te["event_id"] >= 0].assign(alarm=flag5[te["event_id"].to_numpy() >= 0]).groupby("event_id").agg(
            Начало=("time", "min"), Окон=("error", "size"), Сработало=("alarm", "sum"), Макс_ошибка=("error", "max"))
        ev["Найден"] = ev["Сработало"] > 0

        k = st.columns(5)
        k[0].metric("Precision", f"{pr:.3f}")
        k[1].metric("Recall", f"{rc:.3f}")
        k[2].metric("F1", f"{f1:.3f}")
        k[3].metric("ROC-AUC (не зависит от порога)", f"{res5['lstm']['roc_auc']:.3f}")
        k[4].metric("Найдено участков", f"{int(ev['Найден'].sum())} из {len(ev)}")

        ds = te.iloc[:: max(1, len(te) // st.session_state.max_points)]
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=ds["time"], y=ds["error"], mode="lines", name="Ошибка реконструкции",
                                 line=dict(color=PALETTE[0], width=1)))
        ta = te[te["actual"] == 1]
        fig.add_trace(go.Scatter(x=ta["time"], y=ta["error"], mode="markers", name="Истинно аномальные окна",
                                 marker=dict(color="red", size=4, opacity=0.7)))
        fig.add_hline(y=thr5, line_dash="dash", line_color="black", annotation_text=f"порог {thr5:.3f}")
        style(fig, "Ошибка реконструкции LSTM-AE на тестовых окнах (Flying Laptop)", xtitle="Время", ytitle="MSE")
        show(fig, "l5_error")

        l, r = st.columns(2)
        with l:
            st.markdown("**Матрица ошибок (окна)**")
            table(pd.DataFrame([[tn, fp], [fn, tp]], index=["Факт: норма", "Факт: аномалия"],
                               columns=["Прогноз: норма", "Прогноз: аномалия"]))
            st.markdown("**LSTM-AE против PCA (порог из ЛР5)**")
            table(read_csv_file("lab5_lstm_vs_pca.csv").rename(columns={"Unnamed: 0": "Метод"}).round(3))
        with r:
            st.markdown("**Чувствительность порога (из ЛР5)**")
            table(read_csv_file("lab5_threshold_sensitivity.csv").round(3))
        st.markdown("**Размеченные участки аномалий и срабатывания при выбранном пороге**")
        table(ev.reset_index().style.format({"Макс_ошибка": "{:.3f}"}), hide_index=True)
        st.caption("Ограничение из ЛР5: в тестовом файле значения сигнала в помеченных точках не отличаются от остальных, "
                   "поэтому precision высокий, а recall низкий.")


# =============================================================================
# Страница 5. Батареи (ЛР1): прогноз остаточного ресурса
# =============================================================================
elif page == "Батареи (ЛР1)":
    st.header("Остаточный ресурс батарей NASA (ЛР1)")
    st.caption("Полносвязная сеть из ЛР1: 9 признаков цикла, 16 нейронов, на выходе RUL (число циклов до падения ёмкости до 1.4 А·ч). "
               "Обучена на B0005 и B0006, тестовая батарея - B0018.")
    cyc = lab1_cycles()
    roles = {"B0005": "обучение", "B0006": "обучение", "B0018": "тест, сеть её не видела", "B0007": "не дошла до 1.4 А·ч, в модель не входила"}
    cells = sorted(cyc["cell_id"].unique())
    battery = st.selectbox("Батарея:", cells, index=cells.index("B0018"), format_func=lambda c: f"{c} - {roles.get(c, '')}")
    g = cyc[cyc["cell_id"] == battery].reset_index(drop=True)
    has_truth = bool(g["reached_eol"].iloc[0])
    gt = g[g["cycle_index"] <= g["eol_cycle"].iloc[0]] if has_truth else None

    if has_truth:
        mae_, rmse_, r2_ = lab1_rul.regression_scores(gt["rul"], gt["rul_pred"])
        k = st.columns(4)
        k[0].metric("MAE, циклов", f"{mae_:.2f}")
        k[1].metric("RMSE, циклов", f"{rmse_:.2f}")
        k[2].metric("R²", f"{r2_:.3f}")
        k[3].metric("Цикл конца ресурса (EOL)", int(g["eol_cycle"].iloc[0]))
        if battery == "B0018":
            st.caption("Совпадает с ЛР1: MAE 9.62, RMSE 10.72, R² 0.853 на тестовой батарее.")
        elif battery in ("B0005", "B0006"):
            st.caption("Эта батарея входила в обучающую выборку, поэтому ошибка на ней занижена.")
    else:
        st.info("У батареи нет метки RUL (ёмкость не дошла до 1.4 А·ч), поэтому показан только прогноз сети.")

    c1, c2 = st.columns(2)
    with c1:
        fig = go.Figure(go.Scatter(x=g["cycle_index"], y=g["capacity"], mode="lines", name="Ёмкость", line=dict(color=PALETTE[0], width=2)))
        fig.add_hline(y=lab1_rul.EOL_AH, line_dash="dash", line_color="gray", annotation_text="EOL 1.4 А·ч")
        style(fig, f"Деградация ёмкости: {battery}", height=380, xtitle="Номер цикла", ytitle="Ёмкость, А·ч")
        show(fig, "l1_capacity")
    with c2:
        fig = go.Figure()
        if has_truth:
            fig.add_trace(go.Scatter(x=gt["cycle_index"], y=gt["rul"], mode="lines", name="Факт RUL", line=dict(color="#2ca02c", width=3)))
        fig.add_trace(go.Scatter(x=g["cycle_index"], y=g["rul_pred"], mode="lines+markers", name="Прогноз сети",
                                 line=dict(color="#ff7f0e", width=2, dash="dash"), marker=dict(size=4)))
        style(fig, f"Остаточный ресурс: {battery}", height=380, xtitle="Номер цикла", ytitle="RUL, циклов")
        show(fig, "l1_rul")

    cyc_pick = st.slider("Цикл для просмотра:", int(g["cycle_index"].min()), int(g["cycle_index"].max()), int(g["cycle_index"].min()) + 20, key="l1_cycle")
    row = g[g["cycle_index"] == cyc_pick].iloc[0]
    m1, m2, m3 = st.columns(3)
    m1.metric("Ёмкость", f"{row['capacity']:.3f} А·ч")
    m2.metric("Прогноз RUL", f"{row['rul_pred']:.1f} циклов")
    if has_truth and cyc_pick <= g["eol_cycle"].iloc[0]:
        m3.metric("Факт RUL", f"{int(row['rul'])} циклов", f"{row['rul_pred'] - row['rul']:+.1f} (прогноз − факт)", delta_color="off")
    st.caption("Ёмкость и длительность разряда - главные признаки. Без них MAE на тесте растёт с 9.1 до 27.6 циклов (результат ЛР1).")


# =============================================================================
# Страница 6. Классификация SMAP (ЛР2)
# =============================================================================
elif page == "Классификация SMAP (ЛР2)":
    st.header("Классификация состояний подсистемы SMAP (ЛР2)")
    st.caption("Сеть из ЛР2: окно из 50 отсчётов 25 каналов превращается в 150 признаков (6 статистик на канал), на выходе вероятность неисправности. "
               "Разбиение по блокам по 5000 отсчётов, на обучении применён SMOTE.")
    from sklearn.metrics import average_precision_score, roc_auc_score

    X2, y2, groups2, starts2 = lab2_windows()
    proba2 = lab2_proba()
    art2 = lab2_smap.load_artifacts()
    a, b = st.columns(2)
    split_name = a.selectbox("Выборка:", ["test", "val", "train"], format_func={"test": "test (20 % блоков)", "val": "validation", "train": "train (модель их видела)"}.get)
    thr2 = b.slider("Порог вероятности:", 0.05, 0.95, 0.5, step=0.05, key="l2_thr")
    idx2 = art2[f"{split_name}_idx"]
    yt, pt = y2[idx2], proba2[idx2]
    pred2 = pt > thr2
    tp, fp, fn, tn = int((pred2 & (yt == 1)).sum()), int((pred2 & (yt == 0)).sum()), int((~pred2 & (yt == 1)).sum()), int((~pred2 & (yt == 0)).sum())
    prec2 = tp / (tp + fp) if tp + fp else 0.0
    rec2 = tp / (tp + fn) if tp + fn else 0.0
    f12 = 2 * prec2 * rec2 / (prec2 + rec2) if prec2 + rec2 else 0.0
    flag_all = np.zeros(len(y2), dtype=bool); flag_all[idx2] = pred2
    ev_found, ev_total = lab2_smap.events_found(y2, flag_all, groups2, starts2, idx2)
    k = st.columns(5)
    k[0].metric("Precision", f"{prec2:.3f}")
    k[1].metric("Recall", f"{rec2:.3f}")
    k[2].metric("F1", f"{f12:.3f}")
    k[3].metric("ROC-AUC", f"{roc_auc_score(yt, pt):.3f}")
    k[4].metric("Найдено участков", f"{ev_found} из {ev_total}")

    anom_blocks = [g_ for g_ in np.unique(groups2[idx2]) if y2[idx2][groups2[idx2] == g_].any()]
    if anom_blocks:
        best_block = max(anom_blocks, key=lambda g_: int(y2[idx2][groups2[idx2] == g_].sum()))
        block = st.selectbox("Блок с аномалиями:", anom_blocks, index=anom_blocks.index(best_block),
                             format_func=lambda g_: f"блок {g_} (отсчёты {g_ * lab2_smap.BLOCK}–{(g_ + 1) * lab2_smap.BLOCK})")
        m = idx2[groups2[idx2] == block]
        m = m[np.argsort(starts2[m])]
        fig = go.Figure()
        yy = y2[m]
        d = np.diff(np.r_[0, yy, 0])
        for s_, e_ in zip(np.where(d == 1)[0], np.where(d == -1)[0]):
            fig.add_vrect(x0=starts2[m][s_], x1=starts2[m][e_ - 1] + lab2_smap.WINDOW, fillcolor="red", opacity=0.15, line_width=0)
        fig.add_trace(go.Scatter(x=starts2[m], y=proba2[m], mode="lines", name="Вероятность неисправности", line=dict(color=PALETTE[0], width=1.6)))
        fig.add_trace(go.Scatter(x=[None], y=[None], mode="markers", name="Истинная аномалия", marker=dict(color="red", size=10, symbol="square", opacity=0.3)))
        fig.add_hline(y=thr2, line_dash="dash", line_color="black", annotation_text=f"порог {thr2:.2f}")
        style(fig, f"Блок {block}: вероятность неисправности по окнам", height=420, xtitle="Номер отсчёта в файле SMAP test", ytitle="Вероятность")
        fig.update_yaxes(range=[0, 1.02])
        show(fig, "l2_block")
    st.markdown("**Матрица ошибок (окна)**")
    table(pd.DataFrame([[tn, fp], [fn, tp]], index=["Факт: норма", "Факт: неисправность"], columns=["Прогноз: норма", "Прогноз: неисправность"]))
    st.caption("На тесте ROC-AUC 0.760, F1 0.361, найдено 13 участков из 14. В выводе первого запуска ноутбука ЛР2 стояли 0.733 и 14 из 16: "
               "результат зависит от прогона обучения. По ноутбуку ROC-AUC на разных разбиениях блоков 0.62-0.73, то есть задача сложная.")


# =============================================================================
# Страница 7. Снимки (ЛР3)
# =============================================================================
elif page == "Снимки (ЛР3)":
    st.header("Классификация спутниковых снимков EuroSAT (ЛР3)")
    st.caption("Свёрточная сеть из ЛР3: снимок приводится к 64x64 и относится к одному из 10 классов. Точность на тесте ЛР3 - 0.929.")
    from PIL import Image

    model3 = get_model(str(lab3_cnn.MODEL_PATH))
    samples = sorted(lab3_cnn.SAMPLES_DIR.glob("*.png"))
    a, b = st.columns([1, 1])
    with a:
        up = st.file_uploader("Загрузите снимок (PNG/JPG)", type=["png", "jpg", "jpeg"], key="l3_upload")
        pick = st.selectbox("…или выберите пример из ЛР3:", samples, format_func=lambda p: f"{p.stem.split('_', 1)[0]}. настоящий класс: {p.stem.split('_', 1)[1]}")
        img = Image.open(up) if up is not None else Image.open(pick)
        st.image(img.convert("RGB"), caption="Входной снимок (сеть уменьшает его до 64×64)", width=320)
    probs = lab3_cnn.predict(model3, img)
    top = np.argsort(probs)[::-1][:5]
    with b:
        k1, k2 = st.columns(2)
        k1.metric("Предсказанный класс", lab3_cnn.CLASS_NAMES[int(top[0])])
        k2.metric("Уверенность", f"{probs[top[0]] * 100:.1f}%")
        if up is None:
            true_cls = pick.stem.split("_", 1)[1]
            (st.success if true_cls == lab3_cnn.CLASS_NAMES[int(top[0])] else st.warning)(
                f"Настоящий класс: {true_cls} - {'верно' if true_cls == lab3_cnn.CLASS_NAMES[int(top[0])] else 'ошибка сети'}")
        fig = go.Figure(go.Bar(x=[probs[i] * 100 for i in top][::-1], y=[lab3_cnn.CLASS_NAMES[i] for i in top][::-1], orientation="h",
                               marker_color=ACCENT))
        style(fig, "Топ-5 классов, %", height=300, ytitle="")
        fig.update_layout(hovermode="closest")
        show(fig, "l3_top")
    st.caption("Примеры вырезаны из рисунка с предсказаниями ЛР3 (увеличенные тайлы), поэтому ответы могут немного отличаться от исходных. "
               "Произвольный снимок сеть тоже отнесёт к одному из 10 классов EuroSAT, даже если он на них не похож.")
    with st.expander("Отчёт ЛР3 на тесте: precision/recall по классам и матрица ошибок"):
        st.code(lab3_cnn.REPORT_PATH.read_text(encoding="utf-8"))
        st.image(str(lab3_cnn.CONFUSION_PNG))


# =============================================================================
# Страница 4. Настройки
# =============================================================================
else:
    st.header("Настройки")
    st.subheader("Параметры отображения графиков")
    col1, col2 = st.columns(2)
    with col1:
        themes = list(THEMES)
        st.session_state.theme = st.selectbox("Тема графиков:", themes, index=themes.index(st.session_state.theme))
        st.session_state.color = st.color_picker("Основной цвет:", st.session_state.color)
    with col2:
        st.session_state.grid = st.checkbox("Показывать сетку", value=st.session_state.grid)
        st.session_state.animate = st.checkbox("Анимация переходов графиков", value=st.session_state.animate)
        st.session_state.max_points = st.slider("Максимум точек на графике:", 1000, 20000, st.session_state.max_points, step=500,
                                                help="Длинные ряды прореживаются - страница работает быстрее.")
    st.caption("Изменения применяются ко всем страницам сразу.")

    st.subheader("Управление данными")
    b1, b2 = st.columns(2)
    if b1.button("Очистить кэш данных"):
        st.cache_data.clear()
        st.session_state.pop("fc_result", None)
        st.session_state.pop("an_result", None)
        st.success("Кэш данных очищен")
    if b2.button("Сбросить настройки отображения"):
        for k, v in DEFAULTS.items():
            st.session_state[k] = v
        st.rerun()

    st.markdown("---")
    st.subheader("Интегрированные модели")
    rows = [{"Модель": "ЛР1 - RUL батарей (NumPy, полносвязная)", "Файл": "models/lab1_rul_weights.npz",
             "Размер, КБ": round(lab1_rul.WEIGHTS.stat().st_size / 1024), "Вход": "(None, 9)", "Выход": "(None, 1)", "Параметров": "177"}]
    for title, path in [("ЛР2 - классификатор окон SMAP", lab2_smap.MODEL_PATH),
                        ("ЛР3 - CNN снимков EuroSAT", lab3_cnn.MODEL_PATH),
                        ("ЛР4 - LSTM-прогноз (XJTU-SPS)", core.LAB4_MODEL),
                        ("ЛР5 - LSTM-автоэнкодер (Flying Laptop)", core.LAB5_MODEL)]:
        if path.exists():
            mdl = get_model(str(path))
            rows.append({"Модель": title, "Файл": f"models/{path.name}", "Размер, КБ": round(path.stat().st_size / 1024),
                         "Вход": str(mdl.input_shape), "Выход": str(mdl.output_shape), "Параметров": f"{mdl.count_params():,}"})
        else:
            rows.append({"Модель": title, "Файл": f"models/{path.name}", "Размер, КБ": "—", "Вход": "не найден", "Выход": "", "Параметров": ""})
    table(pd.DataFrame(rows))

    st.subheader("Информация о системе")
    import tensorflow as tf

    st.info(f"- Streamlit: `{st.__version__}` · TensorFlow: `{tf.__version__}` · pandas: `{pd.__version__}`\n"
            f"- Текущий набор данных: **{source_name}** ({n:,} × {df.shape[1]})\n"
            f"- Время: `{datetime.now():%Y-%m-%d %H:%M:%S}`")
