# Stage 1: Install lightweight serving dependencies for local mock vLLM
FROM python:3.12-slim AS builder

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

RUN python -m venv /opt/venv
ENV PATH="/opt/venv/bin:$PATH"

RUN pip install --upgrade pip && \
    pip install "fastapi>=0.115.0" "uvicorn[standard]>=0.30.0" "pydantic>=2.8.0"

# Stage 2: Minimal non-root runtime image
FROM python:3.12-slim AS runtime

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PATH="/opt/venv/bin:$PATH" \
    MOCK_PORT=8001 \
    MOCK_TIER=small \
    MOCK_MODEL_NAME=Qwen2.5-3B-Instruct-AWQ \
    MOCK_LATENCY_MS=20 \
    MOCK_FORCE_FAIL=false

RUN groupadd --gid 10001 appuser && \
    useradd --uid 10001 --gid 10001 --shell /usr/sbin/nologin --create-home appuser

WORKDIR /app

COPY --from=builder /opt/venv /opt/venv
COPY --chown=appuser:appuser services/__init__.py ./services/__init__.py
COPY --chown=appuser:appuser services/model_serving ./services/model_serving

USER appuser

EXPOSE 8001 8002 8003

HEALTHCHECK --interval=15s --timeout=3s --start-period=5s --retries=3 \
    CMD python -c "import os, urllib.request; urllib.request.urlopen(f'http://127.0.0.1:{os.environ.get(\"MOCK_PORT\", \"8001\")}/health', timeout=2)" || exit 1

CMD ["sh", "-c", "uvicorn services.model_serving.mock_vllm:app --host 0.0.0.0 --port ${MOCK_PORT}"]
