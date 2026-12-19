import pickle

import numpy as np
import pandas as pd
import pytest

from src.train import build_pipeline


@pytest.fixture
def listings():
    return pd.DataFrame({
        "latitude": [51.51, 51.52, 51.53, 51.54],
        "longitude": [-0.12, -0.13, -0.14, -0.15],
        "accommodates": [1, 2, 4, 6],
        "bathrooms": [1, 1, 1, 2],
        "bedrooms": [1, 1, 2, 3],
        "beds": [1, np.nan, 2, 3],
        "minimum_nights": [1, 1, 2, 3],
        "neighbourhood_cleansed": ["Camden", "Camden", "Westminster", "Westminster"],
        "property_type": ["Room", "Room", "Flat", "House"],
        "room_type": ["Private room", "Private room", "Entire home/apt", "Entire home/apt"],
    })


@pytest.fixture
def pipeline(listings):
    model = build_pipeline(max_iter=5, min_samples_leaf=1)
    model.fit(listings, [70, 95, 220, 350])
    return model


@pytest.fixture
def model_path(tmp_path, pipeline):
    path = tmp_path / "model.pkl"
    with path.open("wb") as file:
        pickle.dump(pipeline, file)
    return path
