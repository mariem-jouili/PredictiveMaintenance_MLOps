
from pathlib import Path

import mlflow
from mlflow import MlflowClient


# ===== 1. Configure MLflow =====

PROJECT_ROOT = Path(__file__).resolve().parents[1]

DB_PATH = PROJECT_ROOT / "training" / "mlflow.db"

EXPERIMENT_NAME = "predictive-maintenance"
MODEL_NAME = "predictive-maintenance-model"
ALIAS = "champion"

# Use the existing MLflow database from TP3
if not DB_PATH.exists():
    raise FileNotFoundError(f"MLflow database not found: {DB_PATH}")

mlflow.set_tracking_uri(f"sqlite:///{DB_PATH.as_posix()}")


# ===== 2. Find the best completed run =====

runs = mlflow.search_runs(
    experiment_names=[EXPERIMENT_NAME],
    filter_string="attributes.status = 'FINISHED'",
    order_by=["metrics.f1 DESC"]
)

# Exclude runs without a test F1-score
if runs.empty or "metrics.f1" not in runs.columns:
    raise ValueError("No evaluated runs found.")

runs = runs.dropna(subset=["metrics.f1"])

if runs.empty:
    raise ValueError("No runs with a valid F1-score found.")

best_run = runs.iloc[0]

run_id = best_run["run_id"]
run_name = best_run["tags.mlflow.runName"]

print("Best run:", run_name)
print("Run ID:", run_id)
print(f"F1-score: {best_run['metrics.f1']:.4f}")


# ===== 3. Register the best model =====

model_uri = f"runs:/{run_id}/model"

registered_model = mlflow.register_model(
    model_uri=model_uri,
    name=MODEL_NAME
)

print("Registered model:", MODEL_NAME)
print("Model version:", registered_model.version)


# ===== 4. Assign the champion alias =====

client = MlflowClient()

client.set_registered_model_alias(
    name=MODEL_NAME,
    alias=ALIAS,
    version=registered_model.version
)

print(f"Alias '{ALIAS}' -> version {registered_model.version}")

print("Champion URI:", f"models:/{MODEL_NAME}@{ALIAS}")
