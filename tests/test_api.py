import pytest
from fastapi.testclient import TestClient

from src.api import app

BODY = {
    "amt_income_total": 200000,
    "amt_credit": 500000,
    "name_income_type": "Working",
    "name_education_type": "Higher education",
}

@pytest.fixture(scope="module")
def client():
    with TestClient(app) as c:
        yield c


def test_health(client):
    assert client.get("/health").json() == {"status": "ok"}


def test_predict(client):
    response = client.post("/predict", json=BODY)
    assert response.status_code == 200
    data = response.json()
    assert 0 <= data["default_probability"] <= 1
    assert data["decision"] in {"APPROVE", "REJECT"}
    assert len(data["top_risk_factors"]) <= 3


@pytest.mark.parametrize("change", [
    {"amt_credit": -1},
    {"ext_source_2": 5},
    {"campo_inventado": 1},
])
def test_invalid_input(client, change):
    response = client.post("/predict", json={**BODY, **change})
    assert response.status_code == 422