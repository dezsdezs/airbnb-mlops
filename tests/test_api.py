from fastapi.testclient import TestClient

from src import api


def test_predict(monkeypatch, model_path, listings, pipeline):
    monkeypatch.setattr(api, "MODEL_PATH", model_path)
    listing = listings.iloc[1].drop("beds").to_dict()
    expected = pipeline.predict(listings.iloc[[1]])[0]

    with TestClient(api.app) as client:
        response = client.post("/predict", json=listing)

    assert response.status_code == 200
    assert response.json() == {"price": round(float(expected), 2)}
