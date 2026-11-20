# ── Stage 1: Build Vite React frontend ─────────────────────────────────────
FROM node:20-slim AS frontend-build
WORKDIR /app/frontend
COPY frontend/package*.json ./
RUN npm ci
COPY frontend/src ./src
COPY frontend/public ./public
COPY frontend/index.html ./
COPY frontend/vite.config.* ./
RUN npm run build

# ── Stage 2: Python runtime (Econz RAG backend) ─────────────────────────────
FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PORT=8080

WORKDIR /app

# Build tools are only needed while installing wheels; they are removed in the same layer.
# curl stays for the container health check.
COPY requirements.txt .
RUN apt-get update && apt-get install -y --no-install-recommends build-essential curl \
    && pip install --no-cache-dir --upgrade pip \
    && pip install --no-cache-dir -r requirements.txt \
    && apt-get purge -y --auto-remove build-essential \
    && rm -rf /var/lib/apt/lists/*

# Copy application directories, templates, & local vector database
COPY src/ ./src/
COPY api/ ./api/
COPY templates/ ./templates/
COPY data/qdrant_db/ ./data/qdrant_db/
# The admin's "Ingest all" button runs scripts/ingest_all.py (and the four phase scripts it calls) as a child process.
COPY scripts/ ./scripts/

# Copy compiled frontend from Stage 1
COPY --from=frontend-build /app/frontend/dist ./frontend/dist

# Run as an unprivileged user (the local Qdrant store under data/ must stay writable).
RUN useradd --create-home --uid 10001 app \
    && chown -R app:app /app
USER app

EXPOSE 8080

# Cloud Run ignores HEALTHCHECK, but Docker / Compose / Kubernetes-style runners use it.
HEALTHCHECK --interval=30s --timeout=5s --start-period=60s --retries=3 \
    CMD curl -fsS "http://localhost:${PORT:-8080}/api/health" || exit 1

# --proxy-headers: trust X-Forwarded-* from the Cloud Run / load-balancer front end.
CMD ["sh", "-c", "exec uvicorn api.server:app --host 0.0.0.0 --port ${PORT:-8080} --proxy-headers"]
