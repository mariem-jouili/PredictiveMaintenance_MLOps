
from pathlib import Path
import mlflow

# 1. Configure MLflow tracking
BASE_DIR = Path(__file__).resolve().parent
DB_PATH = BASE_DIR / "mlflow.db"

if not DB_PATH.exists():
    raise FileNotFoundError(f"Database not found: {DB_PATH}")

mlflow.set_tracking_uri(f"sqlite:///{DB_PATH.as_posix()}")

# 2. Define the experiment name
EXPERIMENT_NAME = "predictive-maintenance"

# 3. Retrieve and sort completed runs
runs = mlflow.search_runs(
    experiment_names=[EXPERIMENT_NAME],
    filter_string="attributes.status = 'FINISHED'",
    order_by=["metrics.f1 DESC"]
)

# 4. Check available runs
if runs.empty or "metrics.f1" not in runs.columns:
    raise ValueError("No runs with F1-score found.")

runs = runs.dropna(subset=["metrics.f1"])

if runs.empty:
    raise ValueError("No valid F1-score found.")

# 5. Select relevant columns
columns = [
    "tags.mlflow.runName",
    "params.n_estimators",
    "params.max_depth",
    "metrics.accuracy",
    "metrics.precision",
    "metrics.recall",
    "metrics.f1"
]

# 6. Display all runs
print("\nAll MLflow runs:")
print(runs[columns].to_string(index=False))

# 7. Select the best run
best_run = runs.iloc[0]

print("\n" + "=" * 50)
print("Best run based on F1-score")
print("=" * 50)

print("Run name:", best_run["tags.mlflow.runName"])
print("Run ID:", best_run["run_id"])
print("n_estimators:", best_run["params.n_estimators"])
print("max_depth:", best_run["params.max_depth"])
print(f"Accuracy:  {best_run['metrics.accuracy']:.4f}")
print(f"Precision: {best_run['metrics.precision']:.4f}")
print(f"Recall:    {best_run['metrics.recall']:.4f}")
print(f"F1-score:  {best_run['metrics.f1']:.4f}")
