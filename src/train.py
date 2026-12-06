import os
import pickle
from pathlib import Path

import boto3
import numpy as np
import pandas as pd
from dotenv import load_dotenv
from sklearn.compose import ColumnTransformer, TransformedTargetRegressor
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_absolute_error, mean_absolute_percentage_error, root_mean_squared_error
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

NUM_COLS = ["latitude", "longitude", "accommodates", "bathrooms", "bedrooms", "beds", "minimum_nights"]
CAT_COLS = ["neighbourhood_cleansed", "property_type", "room_type"]
TARGET = "price"


def read_s3_csv(bucket, key):
    s3 = boto3.client(
        "s3",
        endpoint_url=os.environ["S3_ENDPOINT_URL"],
        aws_access_key_id=os.environ["AWS_ACCESS_KEY_ID"],
        aws_secret_access_key=os.environ["AWS_SECRET_ACCESS_KEY"],
        region_name="ru-central1",
    )
    response = s3.get_object(Bucket=bucket, Key=key)
    return pd.read_csv(response["Body"], dtype={"listing_id": str})


def build_pipeline(**model_params):
    preprocess = ColumnTransformer([
        ("num", SimpleImputer(strategy="median"), NUM_COLS),
        ("cat", Pipeline([
            ("fill", SimpleImputer(strategy="constant", fill_value="missing")),
            ("encode", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]), CAT_COLS),
    ])
    model = TransformedTargetRegressor(
        regressor=HistGradientBoostingRegressor(random_state=42, **model_params),
        func=np.log1p,
        inverse_func=np.expm1,
    )
    return Pipeline([("preprocess", preprocess), ("model", model)])


def regression_metrics(y_true, y_pred):
    return {
        "MAE": mean_absolute_error(y_true, y_pred),
        "MAPE": 100 * mean_absolute_percentage_error(y_true, y_pred),
        "RMSLE": root_mean_squared_error(np.log1p(y_true), np.log1p(y_pred)),
    }


def split_by_snapshot(df):
    month = pd.to_datetime(df["snapshot_date"]).dt.month
    return df[month == 3], df[month == 6], df[month == 9]


def main():
    load_dotenv()

    df = read_s3_csv(os.environ["S3_BUCKET"], os.environ["S3_KEY"])
    print(f"Прочитано из S3: {len(df)} строк")
    df = df.drop_duplicates()
    train, valid, test = split_by_snapshot(df)
    print(f"Без дубликатов: train {len(train)}, validation {len(valid)}, test {len(test)}")

    pipeline = build_pipeline()
    pipeline.fit(train[NUM_COLS + CAT_COLS], train[TARGET])

    for name, part in [("validation", valid), ("test", test)]:
        metrics = regression_metrics(part[TARGET], pipeline.predict(part[NUM_COLS + CAT_COLS]))
        print(f"{name}: " + ", ".join(f"{k} {v:.3f}" for k, v in metrics.items()))

    model_path = Path(os.getenv("MODEL_PATH", "models/model.pkl"))
    model_path.parent.mkdir(parents=True, exist_ok=True)
    with open(model_path, "wb") as f:
        pickle.dump(pipeline, f)
    print(f"Модель сохранена: {model_path}")


if __name__ == "__main__":
    main()
