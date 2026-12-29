FROM python:3.10-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONPATH=/app/src

WORKDIR /app

COPY requirements-prod.txt .

RUN pip install --no-cache-dir --upgrade pip \
    && pip install --no-cache-dir -r requirements-prod.txt

COPY src/ ./src/
COPY models/model_metadata.json ./models/model_metadata.json

EXPOSE 8000

CMD ["sh", "-c", "uvicorn pune_airpulse.api:app --host 0.0.0.0 --port ${PORT:-8000}"]
