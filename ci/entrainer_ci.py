import shutil
from pathlib import Path

import mlflow.sklearn
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import f1_score, recall_score

# ===== 1. Configure project paths =====
PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = PROJECT_ROOT / "data" / "ai4i2020.csv"
MODEL_PATH = PROJECT_ROOT / "api" / "model"

# ===== 2. Load and prepare the dataset =====
df = pd.read_csv(DATA_PATH)

FEATURES = [
    "Air temperature [K]",
    "Process temperature [K]",
    "Rotational speed [rpm]",
    "Torque [Nm]",
    "Tool wear [min]"
]

X = df[FEATURES]
y = df["Machine failure"]

# ===== 3. Split the dataset =====
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# ===== 4. Train the selected model =====
model = RandomForestClassifier(
    n_estimators=100,
    max_depth=5,
    random_state=42
)

model.fit(X_train, y_train)

# ===== 5. Evaluate the model =====
predictions = model.predict(X_test)

print(f"F1-score: {f1_score(y_test, predictions):.4f}")
print(f"Recall: {recall_score(y_test, predictions):.4f}")

# ===== 6. Save the model locally =====
shutil.rmtree(MODEL_PATH, ignore_errors=True)

mlflow.sklearn.save_model(
    sk_model=model,
    path=str(MODEL_PATH),
    serialization_format="cloudpickle"
)

print(f"Model successfully saved to: {MODEL_PATH}")