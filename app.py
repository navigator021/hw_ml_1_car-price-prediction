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

model = model_data['model']
scaler = model_data['scaler']
encoder = model_data['encoder']
cat_cols = model_data['cat_cols']
columns = model_data['columns']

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
    st.write('Количество автомобилей:', len(df))

    st.subheader('Распределение стоимости автомобилей')

    fig, ax = plt.subplots()
    sns.histplot(df['selling_price'], bins=50, ax=ax)
    st.pyplot(fig)

    st.subheader('Матрица корреляций')

    fig, ax = plt.subplots(figsize=(10, 8))
    sns.heatmap(df.corr(numeric_only=True),
                annot=True, fmt='.2f', cmap='coolwarm', ax=ax)
    st.pyplot(fig)

    st.subheader('Зависимость стоимости от мощности двигателя')

    fig, ax = plt.subplots()
    sns.scatterplot(data=df, x='max_power', y='selling_price', ax=ax)
    st.pyplot(fig)

    st.subheader('Зависимость стоимости от типа коробки передач')

    fig, ax = plt.subplots()
    sns.boxplot(data=df, x='transmission', y='selling_price', ax=ax)
    st.pyplot(fig)

with tab2:
    st.header('Предсказание стоимости автомобиля')

    col1, col2 = st.columns(2)

    with col1:
        year = st.number_input('Год выпуска', 1983, 2026, 2014)
        km_driven = st.number_input('Пробег, км', min_value=0, value=70000)
        mileage = st.number_input('Топливная экономичность', min_value=0.0, value=19.37)
        engine = st.number_input('Объём двигателя, CC', min_value=1, value=1248)
        max_power = st.number_input('Мощность двигателя, bhp', min_value=0.0, value=81.86)

    with col2:
        fuel = st.selectbox('Тип топлива', sorted(df['fuel'].unique()))
        seller_type = st.selectbox('Тип продавца', sorted(df['seller_type'].unique()))
        transmission = st.selectbox('Коробка передач', sorted(df['transmission'].unique()))
        owner = st.selectbox('Владелец', sorted(df['owner'].unique()))
        seats = st.selectbox('Количество мест', sorted(df['seats'].unique()))

    if st.button('Предсказать стоимость'):
        new_data = pd.DataFrame({
            'year': [year],
            'km_driven': [km_driven],
            'mileage': [mileage],
            'engine': [engine],
            'max_power': [max_power],
            'fuel': [fuel],
            'seller_type': [seller_type],
            'transmission': [transmission],
            'owner': [owner],
            'seats': [seats]
        })

        encoded = encoder.transform(new_data[cat_cols])

        encoded = pd.DataFrame(
            encoded,
            columns=encoder.get_feature_names_out(cat_cols)
        )

        new_data = pd.concat(
            [new_data.drop(columns=cat_cols), encoded], axis=1
        )

        new_data = new_data[columns]
        new_data_scaled = scaler.transform(new_data)

        prediction = model.predict(new_data_scaled)[0]

        st.success(f'Предсказанная стоимость: {prediction:,.0f}')

with tab3:
    st.header('Коэффициенты модели')

    coefs = pd.Series(model.coef_, index=columns)
    coefs = coefs.sort_values()

    fig, ax = plt.subplots(figsize=(10, 8))
    coefs.plot(kind='barh', ax=ax)
    ax.set_xlabel('Значение коэффициента')
    ax.set_ylabel('Признак')
    ax.set_title('Коэффициенты Ridge-регрессии')
    ax.axvline(0, color='black')
    st.pyplot(fig)

    st.write('Наиболее значимый признак:', coefs.abs().idxmax())

    st.write(
        'Положительные коэффициенты увеличивают предсказанную '
        'стоимость, отрицательные — уменьшают при прочих равных.'
    )

    st.subheader('Качество модели на тестовой выборке')

    col1, col2, col3 = st.columns(3)

    col1.metric('R²', '0.6029')
    col2.metric('MSE', '2.283e+11')
    col3.metric('Business metric', '26.9%')
