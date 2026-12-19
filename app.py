from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st


def read_predictions(file):
    try:
        df = pd.read_csv(file)
    except (ValueError, FileNotFoundError):
        st.error("Не удалось прочитать CSV. Проверь файл и кодировку")
        st.stop()

    if "prediction" not in df:
        st.error("В CSV нужна колонка prediction")
        st.stop()

    prices = pd.to_numeric(df["prediction"], errors="coerce")
    if prices.empty or not np.isfinite(prices).all() or (prices < 0).any():
        st.error("В колонке prediction должны быть числа от нуля, без пропусков")
        st.stop()
    return prices


st.set_page_config(page_title="Airbnb | Лондон", layout="wide")
st.title("Аренда в Лондоне")
st.caption("Прогноз цены за ночь в фунтах")

with st.expander("Загрузить свои прогнозы"):
    st.write("В каждом CSV нужна колонка prediction с ценой за ночь")
    left, right = st.columns(2)
    base_file = left.file_uploader("Базовая выборка", type="csv")
    new_file = right.file_uploader("Новая выборка", type="csv")

folder = Path(__file__).parent / "predictions"
base_name = "Базовая" if base_file else "Июнь"
new_name = "Новая" if new_file else "Сентябрь"
base = read_predictions(base_file or folder / "june.csv")
new = read_predictions(new_file or folder / "september.csv")
samples = {base_name: base, new_name: new}

st.subheader("Сравнение выборок")
summary = pd.DataFrame({
    "Выборка": list(samples),
    "Объявлений": [len(prices) for prices in samples.values()],
    "Средняя, £": [prices.mean() for prices in samples.values()],
    "Медиана, £": [prices.median() for prices in samples.values()],
    "90-й перцентиль, £": [prices.quantile(0.9) for prices in samples.values()],
})
st.dataframe(summary.round(2), hide_index=True)

left, right = st.columns(2)

with left:
    st.subheader("Распределение цен")
    st.caption("Интервалы по 50 £. Последняя группа включает все цены от 500 £")
    bins = [*range(0, 501, 50), np.inf]
    shares = pd.DataFrame(index=bins[:-1])
    for name, prices in samples.items():
        counts, _ = np.histogram(prices, bins=bins)
        shares[name] = counts / len(prices) * 100

    st.bar_chart(
        shares.round(2),
        stack=False,
        x_label="Цена от, £",
        y_label="Доля объявлений, %",
        color=["#3266A8", "#E2763D"],
    )

with right:
    st.subheader("Разница цен по перцентилям")
    st.caption(f"{new_name} минус {base_name.lower()}. В точке 50 сравниваются медианы")
    percentiles = np.arange(1, 100)
    difference = np.percentile(new, percentiles) - np.percentile(base, percentiles)
    changes = pd.DataFrame({"Разница, £": difference.round(2)}, index=percentiles)
    st.line_chart(changes, x_label="Перцентиль", y_label="Разница, £", color="#3266A8")
