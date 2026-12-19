import pickle

import numpy as np


def test_pipeline(listings, pipeline):
    listings.loc[0, "neighbourhood_cleansed"] = "Hackney"
    features = pipeline["preprocess"].transform(listings)
    predictions = pipeline.predict(listings)

    assert np.isfinite(features).all()
    assert predictions.shape == (len(listings),)
    assert np.isfinite(predictions).all()


def test_save_and_load(listings, pipeline, model_path):
    with model_path.open("rb") as file:
        loaded = pickle.load(file)

    np.testing.assert_allclose(loaded.predict(listings), pipeline.predict(listings))
