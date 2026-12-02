import streamlit as st
import pandas as pd
import numpy as np
import pickle
import matplotlib.pyplot as plt
import seaborn as sns

st.set_page_config(
    page_title='Car Price Prediction',
    layout='wide'
)

df = pd.read_csv('train_processed.csv')

with open('model.pickle', 'rb') as f:
    model_data = pickle.load(f)

st.title('Предсказание стоимости автомобиля')

st.write('Модель машинного обучения на основе Ridge-регрессии')

tab1, tab2, tab3 = st.tabs([
    'Анализ данных',
    'Предсказание стоимости',
    'Коэффициенты модели'
])

with tab1:
    st.header('Исследовательский анализ данных')
    st.dataframe(df.head())

with tab2:
    st.header('Предсказание стоимости автомобиля')

with tab3:
    st.header('Коэффициенты модели')
