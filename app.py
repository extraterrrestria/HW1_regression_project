import pickle
from pathlib import Path
import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st

NUM = ['year', 'km_driven', 'mileage', 'engine', 'max_power', 'seats']
CAT = ['fuel', 'seller_type', 'transmission', 'owner']

st.set_page_config(page_title='Оценка стоимости автомобиля', layout='wide')
st.title('Оценка стоимости автомобиля')
st.caption('Учебная модель (Ridge). Прогноз не является рыночной оценкой.')

root = Path(__file__).resolve().parent


@st.cache_resource
def load_model():
    with (root / 'model.pickle').open('rb') as f:
        return pickle.load(f)


if not (root / 'model.pickle').exists():
    st.error('Не найден model.pickle. Сначала выполни последнюю ячейку ноутбука.')
    st.stop()

model = load_model()
eda = pd.read_csv(root / 'eda.csv')
tab_eda, tab_w, tab_pred = st.tabs(['EDA', 'Веса модели', 'Прогноз'])

with tab_eda:
    st.write(f'В обучающей выборке {len(eda)} автомобилей.')
    c1, c2 = st.columns(2)
    with c1:
        fig, ax = plt.subplots()
        ax.hist(eda.selling_price / 1e6, bins=30)
        ax.set_xlabel('Цена, млн')
        ax.set_ylabel('Количество машин')
        ax.set_title('Распределение цены')
        st.pyplot(fig)
        st.caption('Цена скошена вправо: машин до 1 млн много, дорогих мало.')
    with c2:
        fig, ax = plt.subplots()
        for fuel, g in eda.groupby('fuel'):
            ax.scatter(g.year, g.selling_price / 1e6, s=8, label=fuel, alpha=0.6)
        ax.set_xlabel('Год выпуска')
        ax.set_ylabel('Цена, млн')
        ax.set_title('Цена и год выпуска')
        ax.legend()
        st.pyplot(fig)
        st.caption('Чем новее машина, тем она в среднем дороже.')
    c3, c4 = st.columns(2)
    with c3:
        fig, ax = plt.subplots()
        order = sorted(eda.fuel.unique())
        ax.boxplot([eda.loc[eda.fuel == f, 'selling_price'] / 1e6 for f in order], labels=order)
        ax.set_ylabel('Цена, млн')
        ax.set_title('Цена по типу топлива')
        st.pyplot(fig)
    with c4:
        corr = eda[['selling_price'] + NUM].corr()
        fig, ax = plt.subplots()
        im = ax.imshow(corr, cmap='coolwarm', vmin=-1, vmax=1)
        ax.set_xticks(range(len(corr)), corr.columns, rotation=45, ha='right')
        ax.set_yticks(range(len(corr)), corr.columns)
        fig.colorbar(im)
        ax.set_title('Корреляции признаков')
        st.pyplot(fig)

with tab_w:
    w = pd.read_csv(root / 'weights.csv', index_col=0).coefficient
    w.index = w.index.str.replace('num__', '').str.replace('cat__', '')
    top = w.loc[w.abs().nlargest(15).index].sort_values()
    fig, ax = plt.subplots(figsize=(7, 6))
    ax.barh(top.index, top.values, color=['tab:red' if v < 0 else 'tab:green' for v in top.values])
    ax.set_xlabel('Коэффициент (изменение цены)')
    ax.set_title('15 самых влиятельных признаков Ridge')
    st.pyplot(fig)
    st.caption('Зелёный: признак повышает цену, красный: понижает. Это связь, а не причина.')

with tab_pred:
    st.subheader('Один автомобиль')
    with st.form('one'):
        a, b = st.columns(2)
        row = {
            'year': a.number_input('Год выпуска', 1990, 2025, 2015),
            'km_driven': a.number_input('Пробег, км', 0, 1_000_000, 70000),
            'mileage': a.number_input('Расход (mileage)', 0.0, 50.0, 19.0),
            'engine': b.number_input('Объём двигателя, см3', 500, 5000, 1200),
            'max_power': b.number_input('Мощность, л.с.', 20.0, 500.0, 82.0),
            'seats': float(b.number_input('Число мест', 2, 14, 5)),
        }
        for c in CAT:
            row[c] = st.selectbox(c, sorted(eda[c].dropna().unique()))
        if st.form_submit_button('Предсказать цену'):
            price = model.predict(pd.DataFrame([row])[NUM + CAT])[0]
            st.success(f'Прогноз: {price:,.0f}')
            if price < 0:
                st.warning('Модель вышла за разумный диапазон: линейная модель может давать отрицательные цены.')

    st.subheader('Прогноз по CSV')
    st.download_button('Пример CSV', (root / 'example.csv').read_bytes(), 'example.csv', 'text/csv')
    upload = st.file_uploader('Загрузи CSV с признаками автомобиля', type='csv')
    if upload:
        try:
            data = pd.read_csv(upload)
            missing = sorted(set(NUM + CAT) - set(data.columns))
            if missing:
                raise ValueError('Не хватает столбцов: ' + ', '.join(missing))
            if data.empty:
                raise ValueError('В файле нет строк')
            result = data.assign(predicted_price=model.predict(data[NUM + CAT]))
            st.dataframe(result)
            st.download_button('Скачать прогнозы', result.to_csv(index=False), 'predictions.csv', 'text/csv')
        except Exception as e:
            st.error(f'Не удалось сделать прогноз: {e}')