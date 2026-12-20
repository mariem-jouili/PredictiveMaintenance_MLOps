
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

## TP6 – CI/CD with GitHub Actions and Jenkins

### 1. Difference between CI and CD

Continuous Integration (CI) automatically integrates, builds and tests code changes.

Continuous Delivery (CD) automatically prepares and publishes validated application versions for deployment.

### 2. Why train the model inside the pipeline?

Training the model inside the pipeline improves reproducibility and avoids storing large generated model files in Git. It also ensures that the model is generated using the current training code and dataset.

### 3. What is the purpose of `needs: tests`?

It ensures that the Docker image job starts only when the training and automated tests have completed successfully. If the tests fail, the image is not built or published.

### 4. Why publish the image only from `develop`?

The `develop` branch contains integrated and validated changes. Publishing only from this branch prevents experimental branches from publishing unvalidated application versions.

### 5. Why is ngrok necessary?

GitHub cannot directly access Jenkins running on `localhost:8080` because localhost is only accessible from the local machine.

Ngrok creates a public HTTPS tunnel that allows GitHub to send webhook requests to the local Jenkins server.

### 6. What is a webhook?

A webhook is an HTTP notification sent automatically when an event occurs.

It allows Jenkins to start a pipeline immediately after a Git push instead of periodically checking GitHub for changes.

### 7. Why store the GitHub token in Jenkins Credentials?

Jenkins Credentials securely stores authentication information outside the source code.

This prevents credentials from being committed to Git and allows Jenkins to authenticate with GHCR during image publication.

### 8. Why mount the Docker socket inside Jenkins?

Mounting `/var/run/docker.sock` allows Jenkins to communicate with the host Docker daemon and build Docker images.

However, this provides highly privileged access to the host Docker environment and introduces security risks.

### 9. Differences between GitHub Actions and Jenkins

| Criterion | GitHub Actions | Jenkins |
|---|---|---|
| Hosting | GitHub-hosted runner | Local self-hosted server |
| Configuration | YAML workflow | Groovy Jenkinsfile |
| Maintenance | Managed runners | Manual server maintenance |
| Trigger | Native GitHub events | GitHub webhook |
| Authentication | GITHUB_TOKEN | Jenkins Credentials |

### 10. Experimental results

Both CI/CD pipelines were successfully implemented for the Predictive Maintenance project.

| Validation | Result |
|---|---|
| Automated API tests | 4 passed |
| GitHub Actions on develop | Success |
| GitHub Actions execution time | 2 min 54 s |
| Jenkins on develop | Success |
| Jenkins execution time | 5 min 38 s |
| GitHub webhook | Successful deliveries |
| GHCR publication | Success |
| Jenkins Docker image | jenkins-1 |
| API health check | {"status":"ok"} |
| Final integration branch | develop |
| Final integration commit | db2b9d9 |

### 11. Problems encountered and solutions

- **GitHub Actions test failure:** A deliberate error was introduced into the health endpoint to verify that the pipeline correctly detects failures. The endpoint was then corrected.
- **Ngrok PATH issue:** The Windows PATH was refreshed to make the ngrok command available.
- **Outdated ngrok version:** Ngrok was updated from version 3.3.1 to 3.39.16.
- **Jenkins virtual environment conflict:** Jenkins failed because the virtual environment already existed. Adding the `--clear` option to the `uv venv` command resolved the issue.

### 12. Limitations and improvements

- Recreating the virtual environment requires reinstalling dependencies.
- The ngrok tunnel is temporary and must remain active to receive webhook events.
- The Docker socket introduces security risks.
- The temporary webhook was configured without a shared secret.
- Automated API tests validate functionality but do not guarantee model prediction quality.
- Publishing an image to GHCR does not automatically deploy the application to a production server.

### 13. Conclusion

This practical work automated the machine learning application lifecycle, including model training, automated testing, Docker image construction and publication to GHCR.

Both GitHub Actions and Jenkins successfully executed their pipelines after a Git push to the develop branch. The published Jenkins image was downloaded and tested successfully.

This implementation improves reproducibility, automation and reliability in the MLOps workflow.

## TP7 – Kubernetes Deployment (Bonus)

### Objective

Deploy and orchestrate the Predictive Maintenance API using Kubernetes and Minikube.

### Implementation

- Minikube v1.39.0 with Docker driver.
- Kubernetes v1.37.0.
- Deployment with two replicas.
- NodePort Service.
- Reuse of the Docker image published through Jenkins (`jenkins-1`).
- Local image loading into Minikube.
- Port forwarding for local API access.

### Results

| Component | Result |
|---|---|
| Deployment | Successful |
| Service | Created |
| Running pods | 2/2 |
| Container restarts | 0 |
| API port | 8002 |
| Health endpoint | {"status":"ok"} |

### Limitations

This implementation uses a local single-node cluster and an embedded ML model.

The advanced TP7 experiments, including ConfigMap, health probes, scaling, rolling updates, rollback and failure diagnosis, were not implemented in this simplified deployment.

### Conclusion

The Predictive Maintenance API was successfully deployed on Kubernetes. This implementation demonstrates container orchestration, replication and service exposure, completing the basic deployment stage of the MLOps lifecycle.