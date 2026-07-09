# Dockerfile for the FastAPI backend.
# Build:  docker build -t cancer-diagnosis-api .
# Run:    docker run -p 8000:8000 cancer-diagnosis-api

FROM python:3.11-slim

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY src/ ./src/
COPY api/ ./api/

# Train the model at build time so the image is self-contained.
RUN python src/train_model.py

EXPOSE 8000

CMD ["uvicorn", "api.main:app", "--host", "0.0.0.0", "--port", "8000"]
