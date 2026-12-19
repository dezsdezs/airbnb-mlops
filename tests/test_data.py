from io import BytesIO
from unittest.mock import patch

from src.train import read_s3_csv, split_by_snapshot


def test_read_and_split(monkeypatch):
    monkeypatch.setenv("S3_ENDPOINT_URL", "https://example.com")
    monkeypatch.setenv("AWS_ACCESS_KEY_ID", "test")
    monkeypatch.setenv("AWS_SECRET_ACCESS_KEY", "test")

    csv = b"""listing_id,snapshot_date,price
003,2026-09-17,140
001,2026-03-21,100
002,2026-06-19,120
"""
    with patch("src.train.boto3.client") as client:
        s3 = client.return_value
        s3.get_object.return_value = {"Body": BytesIO(csv)}
        df = read_s3_csv("airbnb", "listings.csv")

    s3.get_object.assert_called_once_with(Bucket="airbnb", Key="listings.csv")
    train, valid, test = split_by_snapshot(df)
    assert train["listing_id"].tolist() == ["001"]
    assert valid["listing_id"].tolist() == ["002"]
    assert test["listing_id"].tolist() == ["003"]
