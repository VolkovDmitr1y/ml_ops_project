import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

st.set_page_config(page_title="Prediction Analysis", layout="wide")
st.title("Анализ предсказаний модели")

uploaded_file = st.file_uploader("Загрузите CSV с предсказаниями", type=["csv"])

if uploaded_file is not None:
    df = pd.read_csv(uploaded_file)

    st.subheader("Данные")
    st.dataframe(df.head())

    st.subheader("Основные статистики")
    st.write("Количество объектов:", len(df))

    pred_cols = [c for c in df.columns if "pred" in c.lower() or c.lower() in ("prediction", "result")]

    if not pred_cols:
        st.warning("Не найдена колонка с предсказаниями. Ожидается колонка 'prediction' или 'pred'.")
    else:
        pred_col = pred_cols[0]

        st.write("Распределение предсказаний:")
        value_counts = df[pred_col].value_counts()
        st.dataframe(value_counts)

        st.write("Описательные статистики:")
        st.dataframe(df[pred_col].describe())

        fig1, ax1 = plt.subplots()
        ax1.bar(value_counts.index.astype(str), value_counts.values)
        ax1.set_title("Распределение предсказаний")
        ax1.set_xlabel("Класс")
        ax1.set_ylabel("Количество")
        st.pyplot(fig1)

        if np.issubdtype(df[pred_col].dtype, np.number):
            fig2, ax2 = plt.subplots()
            ax2.hist(df[pred_col].dropna(), bins=30)
            ax2.set_title("Гистограмма предсказаний")
            ax2.set_xlabel("Значение")
            ax2.set_ylabel("Частота")
            st.pyplot(fig2)

        baseline_file = st.file_uploader(
            "Загрузите базовый CSV для сравнения (опционально)", type=["csv"], key="baseline"
        )

        if baseline_file is not None:
            baseline_df = pd.read_csv(baseline_file)
            if pred_col in baseline_df.columns:
                base_counts = baseline_df[pred_col].value_counts().sort_index()
                new_counts = df[pred_col].value_counts().sort_index()

                compare = pd.DataFrame({
                    "base": base_counts,
                    "new": new_counts
                }).fillna(0)

                st.subheader("Сравнение базовой и новой выборок")
                st.dataframe(compare)

                fig3, ax3 = plt.subplots()
                compare.plot(kind="bar", ax=ax3)
                ax3.set_title("Сравнение распределений предсказаний")
                ax3.set_xlabel("Класс")
                ax3.set_ylabel("Количество")
                st.pyplot(fig3)
else:
    st.info("Загрузите CSV, чтобы увидеть анализ предсказаний.")
