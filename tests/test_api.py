
from fastapi.testclient import TestClient

from api.app import app


# ===== 1. Initialize the test client =====

client = TestClient(app)


# ===== 2. Define valid machine data =====

VALID_MACHINE = {
    "type": "L",
    "air_temperature": 298.5,
    "process_temperature": 308.6,
    "rotational_speed": 1500,
    "torque": 40.0,
    "tool_wear": 100
}


# ===== 3. Test the health endpoint =====

def test_health():

    response = client.get("/health")

    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


# ===== 4. Test a valid prediction =====

def test_predict_valid():

    response = client.post(
        "/predict",
        json=VALID_MACHINE
    )

    assert response.status_code == 200

    result = response.json()

    assert result["machine_failure"] in [0, 1]
    assert "message" in result


# ===== 5. Test an invalid machine type =====

def test_invalid_machine_type():

    invalid_machine = {
        **VALID_MACHINE,
        "type": "X"
    }

    response = client.post(
        "/predict",
        json=invalid_machine
    )

    assert response.status_code == 422


# ===== 6. Test an invalid numerical value =====

def test_invalid_rotational_speed():

    invalid_machine = {
        **VALID_MACHINE,
        "rotational_speed": -1500
    }

    response = client.post(
        "/predict",
        json=invalid_machine
    )

    assert response.status_code == 422


# ===== 7. Test a missing required field =====

def test_missing_field():

    invalid_machine = VALID_MACHINE.copy()

    del invalid_machine["torque"]

    response = client.post(
        "/predict",
        json=invalid_machine
    )

    assert response.status_code == 422
