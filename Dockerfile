# Single-container deployment: FastAPI serves both the API and the static
# frontend, and the FAISS index is baked into the image at build time (see
# README "Deploying" section) so there's nothing to configure at runtime
# except the two API keys.
FROM python:3.11-slim

# faiss / torch need a couple of system libs to import cleanly on slim images
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

COPY requirements.txt .
# CPU-only torch wheel keeps the image small -- we never need GPU at runtime,
# only during the offline index build (see scripts/build_index.py).
RUN pip install --no-cache-dir --extra-index-url https://download.pytorch.org/whl/cpu -r requirements.txt

COPY backend/ backend/
COPY frontend/ frontend/
# The built index (backend/index/index.faiss + metadata.jsonl + build_info.json)
# must exist BEFORE building this image -- run scripts/build_index.py locally
# or on Colab first, then commit/copy backend/index/ in. See README.
COPY backend/index/ backend/index/

# Hugging Face Spaces expects the app on port 7860; Render sets $PORT itself.
# This works for both.
ENV PORT=7860
EXPOSE 7860

CMD ["sh", "-c", "uvicorn backend.main:app --host 0.0.0.0 --port ${PORT}"]
