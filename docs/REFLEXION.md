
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
TP5 - Docker and Docker Compose

1. What is the difference between an image and a container?

A Docker image contains the application code,
dependencies, and configuration.

A container is a running instance of an image.

2. Why copy requirements.txt before the application code?

Docker caches dependency layers, reducing build
time when only the application code changes.

3. What happens if we omit the -p option?

The container port is not published to the host.

The API cannot be accessed through localhost:8000
using the default Docker network configuration.

4. Why use mlflow instead of localhost?

Docker Compose allows containers to communicate
using their service names.

FastAPI connects to the MLflow server using:

http://mlflow:5000

The official model is loaded using:

models:/predictive-maintenance-model@champion

5. How is model persistence ensured?

The mlflow-data volume stores the MLflow database
and model artifacts.

docker compose down: preserves the named volume.

docker compose down -v: removes the named volume and its data.

Model persistence was successfully confirmed
after recreating both containers.

6. Why ignore model artifacts but track the Dockerfile?

Model artifacts are generated files managed by MLflow.

The Dockerfile defines a reproducible application
environment and must be versioned with Git.

7. Why use a dedicated Git branch?

The projet-docker branch isolates Docker-related
changes before merging them into develop.

8. How is the deployment validated?

FastAPI and MLflow were successfully deployed
using Docker Compose.

The following results were obtained:

Both containers are running.

Champion model version 1 is successfully loaded.

GET /health returns HTTP 200.

POST /predict returns HTTP 200.

The prediction returns class 0.

Model persistence is confirmed.

9. Current limitations

Initial deployment requires model export and registration.

FastAPI requires MLflow to be available during startup.

Docker image publication remains pending.

Build, testing, and deployment are not automated yet.

GitHub Actions and Jenkins will address automation
limitations in the following stages.

GHCR publication is deferred to the CI/CD stage.
Docker Hub publication remains pending.