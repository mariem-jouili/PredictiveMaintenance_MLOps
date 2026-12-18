import os
from pathlib import Path

# ===== 1. Configure the local model before importing the API =====
PROJECT_ROOT = Path(__file__).resolve().parents[1]

os.environ["MODEL_URI"] = str(PROJECT_ROOT / "api" / "model")

from fastapi.testclient import TestClient
from api.app import app

client = TestClient(app)

# ===== 2. Define a valid machine =====
VALID_MACHINE = {
    "type": "L",
    "air_temperature": 298.5,
    "process_temperature": 308.6,
    "rotational_speed": 1500,
    "torque": 40.0,
    "tool_wear": 100
}


# ===== 3. Test API health =====
def test_health():
    response = client.get("/health")

    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


# ===== 4. Test valid prediction =====
def test_predict_valid():
    response = client.post("/predict", json=VALID_MACHINE)

    assert response.status_code == 200
    assert response.json()["machine_failure"] in [0, 1]
    assert "message" in response.json()


# ===== 5. Test invalid machine type =====
def test_invalid_machine_type():
    invalid_machine = dict(VALID_MACHINE, type="X")

    response = client.post("/predict", json=invalid_machine)

    assert response.status_code == 422


# ===== 6. Test missing required field =====
def test_missing_field():
    invalid_machine = VALID_MACHINE.copy()
    del invalid_machine["torque"]

    response = client.post("/predict", json=invalid_machine)

    assert response.status_code == 422