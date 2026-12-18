
from pathlib import Path

import mlflow
from mlflow import MlflowClient


# ===== 1. Configure MLflow =====

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DB_PATH = PROJECT_ROOT / "training" / "mlflow.db"

mlflow.set_tracking_uri(f"sqlite:///{DB_PATH.as_posix()}")

EXPERIMENT_NAME = "predictive-maintenance"
MODEL_NAME = "predictive-maintenance-model"
ALIAS = "champion"

client = MlflowClient()


# ===== 2. Find the second experiment =====

runs = mlflow.search_runs(
    experiment_names=[EXPERIMENT_NAME],
    filter_string=(
        "tags.mlflow.runName = 'essai-2' "
        "AND attributes.status = 'FINISHED'"
    ),
    order_by=["metrics.f1 DESC"]
)

if runs.empty:
    raise ValueError("Run essai-2 not found.")

run_id = runs.iloc[0]["run_id"]


# ===== 3. Register a new model version =====

new_version = mlflow.register_model(
    model_uri=f"runs:/{run_id}/model",
    name=MODEL_NAME
)

print("New model version:", new_version.version)


# ===== 4. Retrieve the current champion =====

current_champion = client.get_model_version_by_alias(
    MODEL_NAME,
    ALIAS
)

original_version = current_champion.version

print("Current champion:", original_version)


# ===== 5. Move the alias to the new version =====

try:
    client.set_registered_model_alias(
        MODEL_NAME,
        ALIAS,
        new_version.version
    )

    print(
        "After promotion: champion -> version",
        client.get_model_version_by_alias(
            MODEL_NAME, ALIAS
        ).version
    )

finally:

    # ===== 6. Roll back to the original champion =====

    client.set_registered_model_alias(
        MODEL_NAME,
        ALIAS,
        original_version
    )

    print(
        "After rollback: champion -> version",
        client.get_model_version_by_alias(
            MODEL_NAME, ALIAS
        ).version
    )
