
from pathlib import Path
from typing import Literal
import os

import mlflow
import mlflow.sklearn
import pandas as pd

from fastapi import FastAPI
from pydantic import BaseModel, Field


# ===== 1. Configure MLflow =====

PROJECT_ROOT = Path(__file__).resolve().parents[1]

DB_PATH = PROJECT_ROOT / "training" / "mlflow.db"

TRACKING_URI = os.getenv(
    "MLFLOW_TRACKING_URI",
    f"sqlite:///{DB_PATH.as_posix()}"
)

mlflow.set_tracking_uri(TRACKING_URI)

MODEL_URI = os.getenv(
    "MODEL_URI",
    "models:/predictive-maintenance-model@champion"
)


# ===== 2. Create the FastAPI application =====

app = FastAPI(
    title="Predictive Maintenance API",
    description="Machine failure prediction using MLflow Registry",
    version="1.0.0"
)



# ===== 3. Load the champion model once =====

model = mlflow.sklearn.load_model(MODEL_URI)

print(f"Model loaded from: {MODEL_URI}")


# ===== 4. Define and validate input data =====

class MachineInput(BaseModel):

    type: Literal["L", "M", "H"]

    air_temperature: float = Field(gt=0, allow_inf_nan=False)

    process_temperature: float = Field(gt=0, allow_inf_nan=False)

    rotational_speed: int = Field(gt=0)

    torque: float = Field(ge=0, allow_inf_nan=False)

    tool_wear: int = Field(ge=0)


# ===== 5. Health endpoint =====

@app.get("/health")
def health():

    return {"status": "ko"}


# ===== 6. Prediction endpoint =====

@app.post("/predict")
def predict(machine: MachineInput):

    # Encode machine type as during training
    type_mapping = {
        "L": 0,
        "M": 1,
        "H": 2
    }

    # Convert input data into a DataFrame
    machine_data = pd.DataFrame([{
        "Type": type_mapping[machine.type],
        "Air temperature [K]": machine.air_temperature,
        "Process temperature [K]": machine.process_temperature,
        "Rotational speed [rpm]": machine.rotational_speed,
        "Torque [Nm]": machine.torque,
        "Tool wear [min]": machine.tool_wear
    }])

    # Select features expected by the champion
    machine_data = machine_data[
        list(model.feature_names_in_)
    ]

    # Predict machine failure
    prediction = int(model.predict(machine_data)[0])

    # Return the prediction as JSON
    return {
        "machine_failure": prediction,
        "message": (
            "Machine failure predicted"
            if prediction == 1
            else "No machine failure predicted"
        )
    }
