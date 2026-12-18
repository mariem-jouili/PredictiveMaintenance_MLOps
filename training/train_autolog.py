
from pathlib import Path

import pandas as pd
import mlflow
import mlflow.sklearn

from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split

# 1. Define project paths
BASE_DIR = Path(__file__).resolve().parent
PROJECT_DIR = BASE_DIR.parent

DATA_PATH = PROJECT_DIR / "data" / "ai4i2020.csv"
DB_PATH = BASE_DIR / "mlflow.db"

# 2. Configure MLflow tracking
if not DB_PATH.exists():
    raise FileNotFoundError(f"Database not found: {DB_PATH}")

mlflow.set_tracking_uri(f"sqlite:///{DB_PATH.as_posix()}")

# 3. Load the dataset
df = pd.read_csv(DATA_PATH)

# 4. Encode the Type feature
df["Type"] = df["Type"].map({
    "L": 0,
    "M": 1,
    "H": 2
})

# 5. Select input features and target
features = [
    "Type",
    "Air temperature [K]",
    "Process temperature [K]",
    "Rotational speed [rpm]",
    "Torque [Nm]",
    "Tool wear [min]"
]

X = df[features]
y = df["Machine failure"]

# 6. Split the dataset
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# 7. Set the MLflow experiment
mlflow.set_experiment("predictive-maintenance")

# 8. Enable automatic logging
mlflow.sklearn.autolog(
    serialization_format="cloudpickle"
)

# 9. Start a new MLflow run
with mlflow.start_run(run_name="essai-auto") as run:

    # Initialize the Random Forest model
    model = RandomForestClassifier(
        n_estimators=200,
        max_depth=4,
        random_state=42
    )

    # Train the model and trigger automatic logging
    model.fit(X_train, y_train)

    # Evaluate the model on the test dataset
    test_score = model.score(X_test, y_test)

    # Display results
    print("\n" + "=" * 50)
    print("MLflow Autologging")
    print("=" * 50)

    print("Run name: essai-auto")
    print("Run ID:", run.info.run_id)
    print("Number of features:", model.n_features_in_)
    print(f"Test accuracy: {test_score:.4f}")

    print("\nAutomatic logging completed.")
