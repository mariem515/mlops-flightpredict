
import pytest

from fastapi.testclient import TestClient

import api.app as api_module


VALID_PAYLOAD = {
    "MONTH": 7,
    "DAY": 15,
    "DAY_OF_WEEK": 3,
    "DEP_HOUR": 14,
    "DEP_MINUTE": 30,
    "ARR_HOUR": 17,
    "IS_WEEKEND": 0,
    "SCHEDULED_TIME": 375.0,
    "DISTANCE": 2475.0,
    "AIRLINE": "AA",
    "ORIGIN_AIRPORT": "JFK",
    "DESTINATION_AIRPORT": "LAX"
}


@pytest.fixture
def client(monkeypatch):
    model_path = api_module.DEFAULT_MODEL_PATH

    assert model_path.is_file(), (
        "Modele introuvable. "
        "Executez python -m registry.exporter_modele"
    )

    monkeypatch.setenv("MODEL_PATH", str(model_path))
    monkeypatch.setattr(api_module, "_model", None)

    with TestClient(api_module.app) as test_client:
        yield test_client


@pytest.fixture
def client_without_model(monkeypatch, tmp_path):
    missing_path = tmp_path / "missing_model.pkl"

    monkeypatch.setenv("MODEL_PATH", str(missing_path))
    monkeypatch.setattr(api_module, "_model", None)

    with TestClient(api_module.app) as test_client:
        yield test_client


# Test 1 : endpoint racine
def test_root(client):
    response = client.get("/")

    assert response.status_code == 200
    assert response.json()["service"] == "FlightPredict API"


# Test 2 : API et modele disponibles
def test_health(client):
    response = client.get("/health")

    assert response.status_code == 200
    assert response.json()["status"] == "ok"
    assert response.json()["model_loaded"] is True


# Test 3 : prediction valide
def test_predict_valid(client):
    response = client.post(
        "/predict",
        json=VALID_PAYLOAD
    )

    assert response.status_code == 200

    result = response.json()

    assert result["prediction"] in [0, 1]
    assert 0 <= result["delay_probability"] <= 1

    expected_label = (
        "Delayed (>= 15 min)"
        if result["prediction"] == 1
        else "On time (< 15 min)"
    )

    assert result["label"] == expected_label


# Test 4 : normalisation des codes
def test_normalized_codes(client):
    payload = VALID_PAYLOAD.copy()

    payload["AIRLINE"] = "aa"
    payload["ORIGIN_AIRPORT"] = "jfk"
    payload["DESTINATION_AIRPORT"] = "lax"

    normal_response = client.post(
        "/predict",
        json=VALID_PAYLOAD
    )

    lowercase_response = client.post(
        "/predict",
        json=payload
    )

    assert lowercase_response.status_code == 200

    assert (
        lowercase_response.json()
        == normal_response.json()
    )


# Test 5 : champ obligatoire manquant
def test_missing_required_field(client_without_model):
    payload = VALID_PAYLOAD.copy()

    del payload["AIRLINE"]

    response = client_without_model.post(
        "/predict",
        json=payload
    )

    assert response.status_code == 422


# Tests 6 a 11 : valeurs invalides
@pytest.mark.parametrize(
    "field, value",
    [
        ("MONTH", 13),
        ("DAY", 0),
        ("DEP_HOUR", 25),
        ("DEP_MINUTE", 60),
        ("DISTANCE", -100),
        ("AIRLINE", "")
    ]
)
def test_invalid_values(
    client_without_model,
    field,
    value
):
    payload = VALID_PAYLOAD.copy()
    payload[field] = value

    response = client_without_model.post(
        "/predict",
        json=payload
    )

    assert response.status_code == 422


# Test 12 : etat degrade sans modele
def test_health_without_model(client_without_model):
    response = client_without_model.get("/health")

    assert response.status_code == 200
    assert response.json()["status"] == "degraded"
    assert response.json()["model_loaded"] is False


# Test 13 : prediction impossible sans modele
def test_predict_without_model(client_without_model):
    response = client_without_model.post(
        "/predict",
        json=VALID_PAYLOAD
    )

    assert response.status_code == 503
