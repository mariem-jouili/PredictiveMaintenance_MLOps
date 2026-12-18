
## TP3 - MLflow Tracking

### 1. Which model performs best?

Experiment 3 achieved the highest observed F1-score
(37.21%), with an accuracy of 97.30%.

It uses a Random Forest with 100 trees, a maximum
depth of 5, and five input features.

However, its recall remains low (23.53%), which
indicates that many machine failures are not detected.

### 2. How can we retrieve a specific model?

MLflow assigns a unique run ID to each experiment.

The trained model can be retrieved using:

`runs:/<run_id>/model`

This allows us to reuse a trained model without
retraining it.

### 3. How does MLflow improve reproducibility?

MLflow records parameters, metrics, trained models,
artifacts, and dependency information.

Git tracks the source code, while MLflow tracks
machine learning experiments.

Docker will further improve environment reproducibility.


## TP4 - MLflow Model Registry and FastAPI

### 1. How can we designate the official model?

The best model is registered in MLflow Model Registry
under the name `predictive-maintenance-model`.

The `champion` alias identifies the official model.

The model can be loaded using:

`models:/predictive-maintenance-model@champion`

### 2. How can an application use the model?

FastAPI exposes the trained model through two endpoints:

- GET /health: checks API availability.
- POST /predict: predicts machine failure from JSON data.

Pydantic validates input data before prediction.

### 3. What happens when the champion changes?

The champion alias can be assigned to another model
version without changing the API source code.

The API must be restarted to load the new champion.

A rollback restores the previous model version.

### 4. How is the API validated?

The API was successfully tested using Swagger
and five automated Pytest tests.

All five tests passed:

- Health endpoint.
- Valid prediction.
- Invalid machine type.
- Invalid rotational speed.
- Missing required field.

### 5. Current limitations

- The model has a low failure detection recall.
- Model selection reused the test dataset.
- The Registry is stored in a local SQLite database.
- API tests currently depend on the local Registry.
- The deployment environment is not containerized yet.

Docker and CI/CD will address deployment and
automation limitations in the following stages.
