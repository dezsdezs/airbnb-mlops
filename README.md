# Airbnb MLOps

Проект по курсу ML/DLOps, НИУ ВШЭ «Аналитика больших данных»

Данные: Inside Airbnb, Лондон

## Данные

CSV лежит в Yandex Object Storage:

- endpoint: `https://storage.yandexcloud.net`
- bucket: `mlops26-course-bucket`
- key: `prepared/train.csv`

Копия того же файла лежит локально в `data/train.csv` - на случай, если S3 недоступен

## Окружение

```bash
conda create -n mlops26 python=3.11 -y
conda activate mlops26
pip install boto3 pandas notebook ipykernel
python -m ipykernel install --user --name mlops26
```

## Доступ к S3

Ключи лежат в `secretkeys.py` в корне проекта:

```python
KEY_ID = "..."
ACCESS_KEY = "..."
```

`KEY_ID` - идентификатор ключа, `ACCESS_KEY` - секретный ключ

## Запуск

Обычно открываю ноутбуки в Jupyter Notebook или Google Colab и запускаю ячейки по порядку сверху вниз

- Jupyter Notebook: `conda activate mlops26`, затем `jupyter notebook`, ядро `Python (mlops26)`
- Google Colab: загрузить в Files `secretkeys.py`, а `train.csv` положить в папку `data`

## Структура

- `01_read_data.ipynb` - чтение CSV из S3, а если S3 недоступен - из локальной копии
