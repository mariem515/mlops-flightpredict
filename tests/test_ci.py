
import joblib
import numpy as np

from ci.entrainer_ci import MODEL_PATH

from training.train_models import (
    load_data,
    FEATURE_COLUMNS
)


def test_model_artifact_exists():

    assert MODEL_PATH.is_file()

    assert MODEL_PATH.stat().st_size > 0


def test_model_features():

    model = joblib.load(MODEL_PATH)

    assert list(model.feature_names_in_) == FEATURE_COLUMNS

    assert set(model.classes_) == {0, 1}


def test_model_predictions():

    model = joblib.load(MODEL_PATH)

    _, X_test, _, _ = load_data()

    sample = X_test.head(5)

    predictions = model.predict(sample)

    probabilities = model.predict_proba(sample)

    assert len(predictions) == 5

    assert set(predictions).issubset({0, 1})

    assert probabilities.shape == (5, 2)

    assert np.all(probabilities >= 0)

    assert np.all(probabilities <= 1)

    assert np.allclose(
        probabilities.sum(axis=1),
        1.0
    )
