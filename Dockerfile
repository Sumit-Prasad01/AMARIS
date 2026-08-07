FROM python:3.11-slim

# Keep Python output visible in container logs and avoid writing bytecode into
# the mounted source tree.
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    HF_HOME=/home/appuser/.cache/huggingface \
    TRANSFORMERS_CACHE=/home/appuser/.cache/huggingface/transformers

WORKDIR /app

# Build/runtime libraries needed by scientific Python packages and PDF tools.
RUN apt-get update \
    && apt-get install --no-install-recommends -y \
        build-essential \
        libgomp1 \
    && rm -rf /var/lib/apt/lists/*

# Install dependencies before copying the application so dependency layers are
# reusable when only source files change. These three packages are imported by
# the active application but are not currently listed in requirements.txt.
COPY requirements.txt setup.py ./
RUN pip install --upgrade pip \
    && pip install -r requirements.txt \
    && pip install pydantic-settings langchain-text-splitters langgraph

COPY api ./api
COPY frontend ./frontend
COPY src ./src
COPY artifacts ./artifacts

# The app writes uploaded PDFs and logs at runtime. A non-root user keeps those
# writes safe when the container is deployed outside local development.
RUN useradd --create-home --shell /usr/sbin/nologin appuser \
    && mkdir -p /app/logs /app/artifacts/data \
    && chown -R appuser:appuser /app
USER appuser

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=30s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/api/v1/health', timeout=3)"

# Default container role: FastAPI. For the UI, override the command with:
# streamlit run frontend/app.py --server.address=0.0.0.0 --server.port=8501
CMD ["uvicorn", "api.main:app", "--host", "0.0.0.0", "--port", "8000"]
