# ==============================================================================
# Stage 1: Build React 18 + TypeScript + Tailwind SPA into static bundle
# ==============================================================================
FROM node:20-alpine AS frontend-builder

WORKDIR /app/frontend

COPY frontend/package.json frontend/package-lock.json ./
RUN npm ci --no-audit --no-fund

COPY frontend/ ./
RUN npm run build

# ==============================================================================
# Stage 2: Lightweight Python 3.11 CPU Runtime for Google Cloud Run
# ==============================================================================
FROM python:3.11-slim AS runtime

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PYTHONPATH=/app:/app/backend \
    PORT=8080

WORKDIR /app

# Minimal shared libraries required by headless OpenCV & ONNXRuntime CPU wheels
RUN apt-get update && apt-get install -y --no-install-recommends \
    libglib2.0-0 \
    libgomp1 \
    && rm -rf /var/lib/apt/lists/*

COPY backend/requirements.txt ./backend/requirements.txt
RUN pip install --no-cache-dir --upgrade pip \
    && pip install --no-cache-dir -r ./backend/requirements.txt

# Copy backend source and seed crisis dataset, plus compiled SPA bundle
COPY backend/ ./backend/
COPY --from=frontend-builder /app/frontend/dist ./frontend/dist

# Run as non-root user while allowing runtime UAV video/keyframe generation in backend/data
RUN useradd --create-home --uid 10001 drishti \
    && mkdir -p /app/backend/data \
    && chown -R drishti:drishti /app/backend/data

USER drishti

EXPOSE 8080

CMD ["sh", "-c", "uvicorn backend.main:app --host 0.0.0.0 --port ${PORT:-8080}"]
