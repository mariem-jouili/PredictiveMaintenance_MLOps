
from pathlib import Path

import mlflow
import mlflow.sklearn
import pandas as pd

# 1. Configure MLflow tracking
BASE_DIR = Path(__file__).resolve().parent
DB_PATH = BASE_DIR / "mlflow.db"

if not DB_PATH.exists():
    raise FileNotFoundError(f"Database not found: {DB_PATH}")

mlflow.set_tracking_uri(f"sqlite:///{DB_PATH.as_posix()}")

EXPERIMENT_NAME = "predictive-maintenance"

# 2. Retrieve and sort completed runs
runs = mlflow.search_runs(
    experiment_names=[EXPERIMENT_NAME],
    filter_string="attributes.status = 'FINISHED'",
    order_by=["metrics.f1 DESC"]
)

# 3. Check available runs
if runs.empty or "metrics.f1" not in runs.columns:
    raise ValueError("No runs with F1-score found.")

runs = runs.dropna(subset=["metrics.f1"])

if runs.empty:
    raise ValueError("No valid F1-score found.")

# 4. Select the best run
best_run = runs.iloc[0]
run_id = best_run["run_id"]

print("Best run:", best_run["tags.mlflow.runName"])
print("Run ID:", run_id)
print(f"F1-score: {best_run['metrics.f1']:.4f}")

# 5. Load the saved model
model_uri = f"runs:/{run_id}/model"

model = mlflow.sklearn.load_model(model_uri)

print("\nModel loaded successfully.")
print("Model type:", type(model).__name__)
print("Number of features:", model.n_features_in_)
print("n_estimators:", model.n_estimators)
print("max_depth:", model.max_depth)

# 6. Prepare a new machine observation
new_machine = pd.DataFrame([{
    "Type": 0,
    "Air temperature [K]": 298.5,
    "Process temperature [K]": 308.6,
    "Rotational speed [rpm]": 1500,
    "Torque [Nm]": 40.0,
    "Tool wear [min]": 100
}])

# 7. Select the features expected by the model
new_machine = new_machine[model.feature_names_in_]

print("\nInput features:")
print(new_machine.to_string(index=False))

# 8. Predict machine failure
prediction = model.predict(new_machine)[0]

# 9. Display the prediction
print("\n" + "=" * 50)
print("Prediction result")
print("=" * 50)

print("Predicted class:", prediction)

if prediction == 1:
    print("Result: Machine failure detected.")
else:
    print("Result: No machine failure predicted.")

print("\nPrediction completed without retraining.")
