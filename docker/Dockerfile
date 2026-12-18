# ===== 1. Base image =====
FROM python:3.12-slim

# ===== 2. Working directory =====
WORKDIR /app

# ===== 3. Python dependencies =====
COPY requirements.txt .

RUN pip install --no-cache-dir -r requirements.txt

# ===== 4. Copy API and exported model =====
COPY api/app.py api/app.py
COPY api/model/ api/model/

# ===== 5. Environment variables =====
ENV MODEL_URI=/app/api/model
ENV MLFLOW_TRACKING_URI=sqlite:////app/mlflow.db
ENV PYTHONUNBUFFERED=1

# ===== 6. Expose API port =====
EXPOSE 8000

# ===== 7. Start FastAPI =====
CMD ["uvicorn", "api.app:app", "--host", "0.0.0.0", "--port", "8000"]