# Airbnb MLOps

Проект по курсу ML/DLOps, НИУ ВШЭ «Аналитика больших данных»

Модель предсказывает цену аренды за ночь по объявлениям Inside Airbnb в Лондоне:

- данные - из S3
- обработка признаков и модель - в одном sklearn Pipeline
- обучение и API - в Docker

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
├── 04_mlflow.ipynb         # сравнение двух моделей в MLflow
├── src/
│   ├── train.py            # обучение для Docker: S3 -> Pipeline -> model.pkl
│   └── api.py              # FastAPI: POST /predict
├── app.py                  # сравнение прогнозов в Streamlit
├── predictions/            # прогнозы за июнь и сентябрь
├── .github/workflows/tests.yml  # запуск pytest в GitHub Actions
├── tests/                  # чтение данных, Pipeline и API
├── docker/
│   ├── train.Dockerfile    # образ для обучения
│   └── api.Dockerfile      # образ для API
├── compose.yaml            # сервисы train и api с общим volume
├── requirements.txt        # обучение и API
├── requirements-study.txt  # зависимости для ДЗ2
├── requirements-test.txt   # зависимости для pytest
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

- сначала `train`: читает данные из S3, обучает Pipeline, печатает метрики, сохраняет `model.pkl` в volume `models` и завершается
- после него `api`: загружает `model.pkl` из того же volume и слушает порт 8000

Пример запроса из другого терминала:

```bash
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{"latitude": 51.5136, "longitude": -0.1277, "accommodates": 4, "bathrooms": 1, "bedrooms": 2, "beds": 2, "minimum_nights": 2, "neighbourhood_cleansed": "Camden", "property_type": "Entire rental unit", "room_type": "Entire home/apt"}'
```

Ответ:

```json
{"price": 330.11}
```

`bathrooms`, `bedrooms`, `beds` и `minimum_nights` можно не передавать

Остановить: `Ctrl+C`, потом `docker compose down` (с `-v` удалится и volume с моделью)

Без Docker обучение запускается так: `python src/train.py`, модель сохранится в `models/model.pkl`

## ДЗ2

### MLflow

Из корня проекта в окружении `mlops26`:

```bash
pip install -r requirements-study.txt
jupyter notebook 04_mlflow.ipynb
```

Запускаю ячейки сверху вниз. Ноутбук читает локальную копию `data/listings.csv`, если она есть. Иначе берет данные из S3 по настройкам из `.env`

Сравниваю два значения `max_leaf_nodes`. Обе модели обучены на марте, выбираю по MAE на июне

| Макс. листьев | MAE на июне, £ | MAE на сентябре, £ | MAPE на сентябре | RMSLE на сентябре |
| --- | ---: | ---: | ---: | ---: |
| 31 | 89,15 | 82,47 | 28,34% | 0,403 |
| 15 | 92,53 | 85,01 | 29,09% | 0,417 |

Оставил модель из ДЗ1 с ограничением в 31 лист. На июне у нее меньше MAE, на сентябре ниже все три ошибки

MLflow хранит параметры и метрики в `mlflow.db`, а для каждого запуска сохраняет свой `model.pkl` в `mlruns/`. Отдельный сервер не нужен

### Тесты

```bash
pip install -r requirements-test.txt
pytest
```

Проверяю чтение CSV и разбиение по датам, обработку пропусков и новых категорий, число прогнозов, сохранение и загрузку модели, ответ `POST /predict`

Для тестов использую несколько объявлений. Ответ S3 подменяю через `mock`, запрос к API отправляю через `TestClient`. Ключи и запущенные контейнеры не нужны

### GitHub Actions

При каждом `push` и `pull_request` GitHub Actions устанавливает Python 3.12 и зависимости из `requirements-test.txt`, затем запускает `pytest`

[История запусков](https://github.com/dezsdezs/airbnb-mlops/actions/workflows/tests.yml)

### Streamlit

```bash
pip install -r requirements-study.txt
streamlit run app.py
```

По умолчанию приложение открывает `predictions/june.csv` и `predictions/september.csv`. Их создает последняя ячейка `04_mlflow.ipynb`. Готовые файлы есть в репозитории, поэтому можно сразу запустить приложение без S3 и API

Чтобы сравнить другие выборки, в разделе «Загрузить свои прогнозы» можно заменить один или оба CSV. В колонке `prediction` должна быть цена за ночь в фунтах

- В таблице показаны число объявлений, средняя цена, медиана и 90-й перцентиль
- На первом графике сравниваю доли объявлений в одинаковых ценовых интервалах, так как размеры выборок разные
- На втором смотрю, насколько изменились цены по перцентилям. Положительное значение означает, что во второй выборке цена выше

В сентябре медиана прогноза составила 171,07 £, в июне 169,58 £. Доля прогнозов от 500 £ в обоих месяцах около 5%

## Ветки

Для каждой части использую отдельную ветку и Pull Request в `main`

| Ветка | Что добавлено |
| --- | --- |
| `seminar-1-data-loading` | `01_read_data.ipynb`, README, `.gitignore` |
| `feature/training` | `02_training.ipynb`, `requirements.txt`, `.env.example` |
| `feature/pipeline` | `03_pipeline.ipynb`, сохранение `model.pkl` |
| `feature/docker-batch` | `src/train.py`, `docker/train.Dockerfile`, сервис `train` в `compose.yaml` |
| `feature/docker-api` | `src/api.py`, `docker/api.Dockerfile`, сервис `api` в `compose.yaml` |
| `feature/mlflow` | `04_mlflow.ipynb`, сравнение моделей |
| `feature/tests` | Тесты данных, Pipeline и API |
| `feature/ci` | Запуск тестов в GitHub Actions |
| `feature/streamlit` | `app.py` и два CSV с прогнозами |
