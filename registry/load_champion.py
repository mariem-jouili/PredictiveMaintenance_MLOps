
from pathlib import Path

import mlflow
import mlflow.sklearn
import pandas as pd


# ===== 1. Configure MLflow =====

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DB_PATH = PROJECT_ROOT / "training" / "mlflow.db"

mlflow.set_tracking_uri(f"sqlite:///{DB_PATH.as_posix()}")

MODEL_NAME = "predictive-maintenance-model"


# ===== 2. Load the champion by alias =====

model_uri = f"models:/{MODEL_NAME}@champion"

model = mlflow.sklearn.load_model(model_uri)

print("Loaded model:", type(model).__name__)
print("Expected features:", list(model.feature_names_in_))


# ===== 3. Create a new machine observation =====

new_machine = pd.DataFrame([{
    "Type": 0,
    "Air temperature [K]": 298.5,
    "Process temperature [K]": 308.6,
    "Rotational speed [rpm]": 1500,
    "Torque [Nm]": 40.0,
    "Tool wear [min]": 100
}])


# ===== 4. Select and order the expected features =====

new_machine = new_machine[list(model.feature_names_in_)]


# ===== 5. Predict machine failure =====

prediction = int(model.predict(new_machine)[0])

print("Prediction:", prediction)

print(
    "Machine failure predicted"
    if prediction == 1
    else "No machine failure predicted"
)
