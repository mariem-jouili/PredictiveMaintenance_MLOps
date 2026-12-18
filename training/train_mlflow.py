
# ===== 1. Import libraries =====
from pathlib import Path

import pandas as pd
import mlflow
import mlflow.sklearn

from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score
)

# ===== 2. Configure paths =====
BASE_DIR = Path(__file__).resolve().parent.parent

DATA_PATH = BASE_DIR / "data" / "ai4i2020.csv"
MLFLOW_DB_PATH = BASE_DIR / "training" / "mlflow.db"

# ===== 3. Load and prepare the dataset =====
df = pd.read_csv(DATA_PATH)

# Encode the categorical feature
df["Type"] = df["Type"].map({
    "L": 0,
    "M": 1,
    "H": 2
})

# Define all input features
FEATURES = [
    "Type",
    "Air temperature [K]",
    "Process temperature [K]",
    "Rotational speed [rpm]",
    "Torque [Nm]",
    "Tool wear [min]"
]

# Define features without Type
FEATURES_WITHOUT_TYPE = [
    feature for feature in FEATURES
    if feature != "Type"
]

# Define inputs and target
X = df[FEATURES]
y = df["Machine failure"]

# Split the dataset once for all experiments
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# ===== 4. Define the experiment function =====
def run_experiment(run_name, n_estimators, max_depth, features):

    # Select features for the current experiment
    X_train_exp = X_train[features]
    X_test_exp = X_test[features]

    # Start a new MLflow run
    with mlflow.start_run(run_name=run_name) as run:

        # Create the Random Forest model
        model = RandomForestClassifier(
            n_estimators=n_estimators,
            max_depth=max_depth,
            random_state=42
        )

        # Train the model
        model.fit(X_train_exp, y_train)

        # Make predictions
        y_pred = model.predict(X_test_exp)

        # Calculate evaluation metrics
        accuracy = accuracy_score(y_test, y_pred)
        precision = precision_score(
            y_test, y_pred, zero_division=0
        )
        recall = recall_score(
            y_test, y_pred, zero_division=0
        )
        f1 = f1_score(
            y_test, y_pred, zero_division=0
        )

        # Log parameters
        mlflow.log_param("n_estimators", n_estimators)
        mlflow.log_param("max_depth", max_depth)
        mlflow.log_param("random_state", 42)
        mlflow.log_param("test_size", 0.2)
        mlflow.log_param("features", ",".join(features))
        mlflow.log_param("n_features", len(features))

        # Log metrics
        mlflow.log_metric("accuracy", accuracy)
        mlflow.log_metric("precision", precision)
        mlflow.log_metric("recall", recall)
        mlflow.log_metric("f1", f1)

        # Log the trained model
        mlflow.sklearn.log_model(
            model,
            name="model",
            serialization_format="cloudpickle"
        )

        # Display experiment results
        print("\n" + "=" * 50)
        print("Run name:", run_name)
        print("Run ID:", run.info.run_id)
        print("Number of features:", len(features))
        print("n_estimators:", n_estimators)
        print("max_depth:", max_depth)
        print(f"Accuracy:  {accuracy:.4f}")
        print(f"Precision: {precision:.4f}")
        print(f"Recall:    {recall:.4f}")
        print(f"F1-score:  {f1:.4f}")
        print("=" * 50)


# ===== 5. Main program =====
if __name__ == "__main__":

    # Configure MLflow tracking
    mlflow.set_tracking_uri(
        f"sqlite:///{MLFLOW_DB_PATH.as_posix()}"
    )

    # Select the existing experiment
    mlflow.set_experiment("predictive-maintenance")

    # Experiment 1: baseline Random Forest
    run_experiment(
        "essai-1",
        100,
        5,
        FEATURES
    )

    # Experiment 2: simpler Random Forest
    run_experiment(
        "essai-2",
        50,
        3,
        FEATURES
    )

    # Experiment 3: Random Forest without Type
    run_experiment(
        "essai-3",
        100,
        5,
        FEATURES_WITHOUT_TYPE
    )

    print("\nAll experiments completed successfully.")
