import streamlit as st
import pandas as pd
import numpy as np
import pickle
import matplotlib.pyplot as plt
import seaborn as sns

st.set_page_config(
    page_title='Предсказание цены автомобиля',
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

    column_names = {
        'name': 'Марка и модель',
        'year': 'Год выпуска',
        'selling_price': 'Стоимость',
        'km_driven': 'Пробег, км',
        'fuel': 'Тип топлива',
        'seller_type': 'Тип продавца',
        'transmission': 'Коробка передач',
        'owner': 'Владелец',
        'mileage': 'Топливная экономичность',
        'engine': 'Объём двигателя, см³',
        'max_power': 'Мощность, л.с. (bhp)',
        'seats': 'Количество мест'
    }

    st.dataframe(
        df.head().rename(columns=column_names),
        hide_index=True
    )
    
    c1, c2, c3 = st.columns(3)

    c1.metric('Количество автомобилей', len(df))
    c2.metric('Медианная цена', f"{df['selling_price'].median():,.0f}")
    c3.metric('Средний пробег', f"{df['km_driven'].mean():,.0f} км")

    sns.set_theme(style='white', palette=['#B91C1C'])

    st.subheader('Распределения числовых признаков')

    features = {
        'km_driven': 'Пробег, км',
        'mileage': 'Топливная экономичность',
        'engine': 'Объём двигателя',
        'max_power': 'Мощность двигателя'
    }

    plots_col, text_col = st.columns([2, 1])

    with plots_col:
        cols = st.columns(2, gap='small')

        for i, (feature, title) in enumerate(features.items()):
            with cols[i % 2]:

                fig, ax = plt.subplots(figsize=(5, 3))

                sns.histplot(
                    df[feature],
                    bins=30,
                    color='#B91C1C',
                    ax=ax
                )

                ax.set_title(title, fontsize=12)
                ax.set_xlabel('')
                ax.set_ylabel('Количество', fontsize=9)
                ax.tick_params(labelsize=9, length=0)
                ax.grid(False)

                sns.despine()
                fig.tight_layout()

                st.pyplot(fig, width=400)
                plt.close(fig)

    
    st.subheader('Распределения категориальных и дискретных признаков')

    cat_features = {
        'year': 'Год выпуска',
        'seats': 'Количество мест',
        'fuel': 'Тип топлива',
        'seller_type': 'Тип продавца',
        'transmission': 'Коробка передач',
        'owner': 'Владелец'
    }

    category_names = {
        'Diesel': 'Дизель',
        'Petrol': 'Бензин',
        'CNG': 'Метан',
        'LPG': 'Пропан-бутан',
        'Individual': 'Частное лицо',
        'Dealer': 'Дилер',
        'Trustmark Dealer': 'Серт. дилер',
        'Manual': 'Механика',
        'Automatic': 'Автомат',
        'First Owner': 'Первый',
        'Second Owner': 'Второй',
        'Third Owner': 'Третий',
        'Fourth & Above Owner': 'Четвёртый и далее',
        'Test Drive Car': 'Тест-драйв'
    }

    cols = st.columns(3, gap='small')

    for i, (feature, title) in enumerate(cat_features.items()):
        with cols[i % 3]:

            counts = df[feature].value_counts()

            if feature in ['year', 'seats']:
                counts = counts.sort_index()

            counts = counts.rename(index=category_names)

            fig, ax = plt.subplots(figsize=(5, 3))

            bars = ax.bar(
                counts.index.astype(str),
                counts.values,
                color='#B91C1C',
                width=0.55
            )

            
            if feature == 'year':
                ax.set_xticks(range(0, len(counts), 5))
                ax.set_xticklabels(
                    counts.index[::5],
                    rotation=45
                )
            else:
                ax.bar_label(bars, padding=4, fontsize=9)
            
            ax.set_ylim(0, counts.max() * 1.2)

            ax.set_title(title, fontsize=12)
            ax.set_ylabel('Количество', fontsize=9)
            ax.tick_params(labelsize=8, length=0)

            ax.grid(False)

            if feature == 'owner':
                ax.tick_params(axis='x', labelrotation=20)

            sns.despine()
            fig.tight_layout()

            st.pyplot(fig, width=400)
            plt.close(fig)
    
    st.subheader('Матрица корреляций')
    
    corr_col, text_col = st.columns([1, 1.5])
    with corr_col:
        names = {
            'year': 'Год выпуска',
            'selling_price': 'Цена',
            'km_driven': 'Пробег',
            'mileage': 'Экономичность',
            'engine': 'Объём двигателя',
            'max_power': 'Мощность',
            'seats': 'Количество мест'
        }

        corr = df.corr(numeric_only=True)
        corr = corr.rename(index=names, columns=names)

        mask = np.triu(np.ones_like(corr, dtype=bool))

        from matplotlib.colors import LinearSegmentedColormap

        cmap = LinearSegmentedColormap.from_list(
            'red_black', ['#18181B', '#F0F0F0', '#B91C1C']
        )

        fig, ax = plt.subplots(figsize=(6, 5))

        sns.heatmap(
            corr,
            mask=mask,
            annot=True,
            fmt='.2f',
            cmap=cmap,
            vmin=-1,
            vmax=1,
            square=True,
            linewidths=0.5,
            linecolor='#FAFAFA',
            annot_kws={'size': 10},
            cbar_kws={'shrink': 0.7},
            ax=ax
        )

        ax.grid(False)
        ax.tick_params(labelsize=9, length=0)

        plt.xticks(rotation=45, ha='right')
        plt.yticks(rotation=0)

        fig.tight_layout()
        st.pyplot(fig, width=450)
        plt.close(fig)

    with text_col:
        st.markdown('#### Основные выводы')
        st.markdown("""
        Наиболее выраженная положительная корреляция
        наблюдается между стоимостью автомобиля и мощностью
        двигателя (**0.69**).

        Также заметна положительная связь между объёмом
        и мощностью двигателя (**0.68**), объёмом двигателя
        и количеством мест (**0.65**).

        Между годом выпуска и объёмом двигателя линейная
        зависимость практически отсутствует (**0.00**).
        """)

    st.subheader('Связь числовых признаков со стоимостью автомобиля')

    target_plots = {
        'km_driven': 'Пробег, км',
        'mileage': 'Экономичность',
        'engine': 'Объём двигателя',
        'max_power': 'Мощность двигателя'
    }

    plots_col, text_col = st.columns([2, 1])

    with plots_col:
        cols = st.columns(2, gap='small')

        for i, (feature, title) in enumerate(target_plots.items()):
            with cols[i % 2]:

                fig, ax = plt.subplots(figsize=(5, 3.2))

                sns.scatterplot(
                    data=df,
                    x=feature,
                    y='selling_price',
                    color='#B91C1C',
                    alpha=0.45,
                    s=15,
                    ax=ax
                )

                ax.set_title(title, fontsize=11)
                ax.set_xlabel('')
                ax.set_ylabel('Цена, млн', fontsize=9)

                ax.yaxis.set_major_formatter(
                    plt.FuncFormatter(lambda x, pos: f'{x / 1e6:g}')
                )

                ax.tick_params(labelsize=9, length=0)
                ax.grid(False)
                sns.despine()
                fig.tight_layout()

                st.pyplot(fig, width=400)
                plt.close(fig)

    with text_col:
        st.markdown('#### Основные выводы')

        st.markdown("""
        Наиболее выраженная положительная связь
        со стоимостью автомобиля наблюдается у
        **мощности и объёма двигателя**.

        С увеличением **пробега** стоимость автомобиля
        обычно снижается.

        **Топливная экономичность** имеет слабую
        линейную связь со стоимостью автомобиля.
        """)

with tab2:
    st.header('Предсказание стоимости автомобиля')

    col1, col2 = st.columns(2)

    with col1:
        year = st.number_input('Год выпуска', 1983, 2026, 2014)
        km_driven = st.number_input('Пробег, км', min_value=0, value=70000)
        mileage = st.number_input('Топливная экономичность', min_value=0.0, value=19.37)
        engine = st.number_input('Объём двигателя', min_value=1, value=1248)
        max_power = st.number_input('Мощность двигателя', min_value=0.0, value=81.86)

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

    names = {
        'year': 'Год выпуска',
        'km_driven': 'Пробег',
        'mileage': 'Экономичность',
        'engine': 'Объём двигателя',
        'max_power': 'Мощность двигателя',
        'fuel_Diesel': 'Дизель',
        'fuel_Petrol': 'Бензин',
        'fuel_LPG': 'Сжиженный газ',
        'seller_type_Individual': 'Частный продавец',
        'seller_type_Trustmark Dealer': 'Сертифицированный дилер',
        'transmission_Manual': 'Механическая КПП',
        'owner_Second Owner': 'Второй владелец',
        'owner_Third Owner': 'Третий владелец',
        'owner_Fourth & Above Owner': 'Четвёртый и более владелец',
        'owner_Test Drive Car': 'Автомобиль для тест-драйва'
    }

    coefs = pd.Series(model.coef_, index=columns)

    # Перевод количества мест
    for col in columns:
        if col.startswith('seats_'):
            names[col] = 'Количество мест: ' + col.split('_')[1]

    coefs = coefs.rename(index=names).sort_values()

    colors = ['#B91C1C' if v > 0 else '#18181B' for v in coefs]

    fig, ax = plt.subplots(figsize=(8, 6))

    coefs.plot(
        kind='barh',
        color=colors,
        width=0.65,
        ax=ax
    )

    ax.set_xlabel('Значение коэффициента', fontsize=10)
    ax.set_ylabel('')
    ax.axvline(0, color='#A1A1AA', linewidth=0.8)

    ax.tick_params(labelsize=9, length=0)
    ax.grid(False)

    sns.despine(left=True)

    fig.tight_layout()
    st.pyplot(fig, width=700)
    plt.close(fig)

    st.write('Наиболее значимый признак:', coefs.abs().idxmax())