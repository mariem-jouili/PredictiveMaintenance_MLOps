from pathlib import Path

import mlflow
from mlflow.artifacts import download_artifacts


# ===== 1. Configure paths =====

PROJECT_ROOT = Path(__file__).resolve().parents[1]

DB_PATH = PROJECT_ROOT / "training" / "mlflow.db"

EXPORT_PATH = PROJECT_ROOT / "api" / "model"

EXPORT_PATH.mkdir(parents=True, exist_ok=True)


# ===== 2. Configure MLflow =====

mlflow.set_tracking_uri(f"sqlite:///{DB_PATH.as_posix()}")

MODEL_URI = "models:/predictive-maintenance-model@champion"


# ===== 3. Export the champion model =====

exported_path = download_artifacts(
    artifact_uri=MODEL_URI,
    dst_path=str(EXPORT_PATH)
)

print(f"Champion exported to: {exported_path}")