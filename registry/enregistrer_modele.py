
from pathlib import Path

import mlflow
import mlflow.sklearn

from mlflow import MlflowClient


# ===== 1. Load the exported champion =====

PROJECT_ROOT = Path(__file__).resolve().parents[1]

MODEL_PATH = PROJECT_ROOT / "api" / "model"

model = mlflow.sklearn.load_model(str(MODEL_PATH))


# ===== 2. Connect to Docker MLflow =====

mlflow.set_tracking_uri("http://localhost:5000")

mlflow.set_experiment("predictive-maintenance-docker")

MODEL_NAME = "predictive-maintenance-model"


# ===== 3. Register the exported model =====

with mlflow.start_run(run_name="docker-champion"):

    mlflow.log_param("source", "exported-champion")

    model_info = mlflow.sklearn.log_model(
        model,
        name="model",
        serialization_format="cloudpickle"
    )

    registered_model = mlflow.register_model(
        model_uri=model_info.model_uri,
        name=MODEL_NAME
    )


# ===== 4. Assign the champion alias =====

client = MlflowClient()

client.set_registered_model_alias(
    MODEL_NAME,
    "champion",
    registered_model.version
)

print(f"Registered model: {MODEL_NAME}")

print(f"Champion version: {registered_model.version}")

print("Model registered successfully in Docker MLflow")
