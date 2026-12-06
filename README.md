# Airbnb MLOps

Проект по курсу ML/DLOps, НИУ ВШЭ «Аналитика больших данных»

Модель предсказывает цену аренды за ночь по объявлениям Inside Airbnb в Лондоне:

- данные - из S3
- обработка признаков и модель - в одном sklearn Pipeline
- обучение - в Docker

## Данные

CSV лежит в Yandex Object Storage:

- endpoint: `https://storage.yandexcloud.net`
- bucket: `mlops26-course-bucket`
- key: `prepared/listings.csv`

Что внутри:

- три снимка Лондона за 2026 год, всего 20 151 строка
- около 5% строк - полные дубликаты, их удаляем
- цель - `price`, цена за ночь в фунтах
- числовые признаки: `latitude`, `longitude`, `accommodates`, `bathrooms`, `bedrooms`, `beds`, `minimum_nights`
- категориальные: `neighbourhood_cleansed`, `property_type`, `room_type`

Снимки делим по времени:

| Снимок | Строк без дубликатов | Роль |
| --- | --- | --- |
| 21.03.2026 | 5724 | train |
| 19.06.2026 | 6846 | validation |
| 17.09.2026 | 6621 | test |

Для семинара 1 (`01_read_data.ipynb`) используется отдельный файл `prepared/train.csv`: мартовский снимок без дубликатов

## Структура

```
.
├── 01_read_data.ipynb      # семинар 1: чтение CSV из S3 и запасная локальная копия
├── 02_training.ipynb       # обучение модели и метрики
├── 03_pipeline.ipynb       # sklearn Pipeline, сохранение и загрузка model.pkl
├── src/
│   └── train.py            # обучение для Docker: S3 -> Pipeline -> model.pkl
├── docker/
│   └── train.Dockerfile    # образ для обучения
├── compose.yaml            # сервис train и volume для модели
├── requirements.txt
├── .env.example            # шаблон переменных для S3
└── README.md
```

## Доступ к S3

Ключи и параметры S3 задаются в `.env` в корне проекта, шаблон - `.env.example`:

```bash
cp .env.example .env
```

| Переменная | Что это |
| --- | --- |
| `AWS_ACCESS_KEY_ID` | идентификатор ключа (`KEY_ID` в `secretkeys.py`) |
| `AWS_SECRET_ACCESS_KEY` | секретный ключ (`ACCESS_KEY` в `secretkeys.py`) |
| `S3_ENDPOINT_URL` | `https://storage.yandexcloud.net` |
| `S3_BUCKET` | `mlops26-course-bucket` |
| `S3_KEY` | `prepared/listings.csv` |

`01_read_data.ipynb` сделан по шаблону семинара, поэтому берет ключи из `secretkeys.py`

## Окружение

```bash
conda create -n mlops26 python=3.11 -y
conda activate mlops26
pip install -r requirements.txt notebook ipykernel
python -m ipykernel install --user --name mlops26
```

## Ноутбуки

Обычно открываю их в Jupyter Notebook или Google Colab и запускаю ячейки по порядку сверху вниз:

1. `01_read_data.ipynb` - чтение CSV из S3, а если S3 недоступен - из локальной копии `data/train.csv`
2. `02_training.ipynb` - данные, разбиение по снимкам, обработка признаков, обучение и метрики
3. `03_pipeline.ipynb` - то же в одном sklearn Pipeline, сохранение в `models/model.pkl` и предсказание после загрузки

Результат модели, обученной на марте:

| | MAE | MAPE | RMSLE |
| --- | --- | --- | --- |
| validation (июнь) | 89 £ | 31% | 0.43 |
| test (сентябрь) | 82 £ | 28% | 0.40 |
| медиана train на test, для сравнения | 145 £ | 69% | 0.76 |

**Jupyter Notebook:** положить `.env` в корень проекта, затем `conda activate mlops26` и `jupyter notebook`, ядро `Python (mlops26)`

**Google Colab:**

- открыть ноутбук прямо с GitHub, например `https://colab.research.google.com/github/dezsdezs/airbnb-mlops/blob/main/02_training.ipynb`
- добавить ключи в Secrets (значок ключа слева): `AWS_ACCESS_KEY_ID` и `AWS_SECRET_ACCESS_KEY`
- первой ячейкой вставить:

```python
!pip install -q python-dotenv
import os
from google.colab import userdata
os.environ["AWS_ACCESS_KEY_ID"] = userdata.get("AWS_ACCESS_KEY_ID")
os.environ["AWS_SECRET_ACCESS_KEY"] = userdata.get("AWS_SECRET_ACCESS_KEY")
```

- для `01_read_data.ipynb` вместо Secrets загрузить в Files `secretkeys.py`, а `train.csv` положить в папку `data`

## Docker

Нужны Docker с Compose v2 и `.env`:

```bash
docker compose up --build
```

`train` читает данные из S3, обучает Pipeline, печатает метрики, сохраняет `model.pkl` в volume `models` и завершается

Без Docker обучение запускается так: `python src/train.py`, модель сохранится в `models/model.pkl`
