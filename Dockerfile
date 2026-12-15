# PopIntel — CPU-only Python 3.12 container image (API + Streamlit UI + Embedded DuckDB)
# Zero PyTorch/CUDA dependencies; permissive licences only (NFR-09).

FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    POPINTEL_DB_PATH=/app/data/processed/popintel.duckdb \
    FASTEMBED_CACHE_PATH=/app/.cache/fastembed

# Install OpenMP runtime required by LightGBM on Debian slim (no curl needed; stdlib healthcheck)
RUN apt-get update \
    && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Install PopIntel and CPU-only runtime extras first for clean layer caching
COPY pyproject.toml README.md LICENSE ./
COPY src/ ./src/
RUN python -m pip install --no-cache-dir ".[api,ui,ml,agent]"

# Copy runtime configs, SQL schema, committed offline sample bundle, web UI, docs, and reports
COPY configs/ ./configs/
COPY sql/ ./sql/
COPY data/sample/ ./data/sample/
COPY web/ ./web/
COPY docs/ ./docs/
COPY reports/ ./reports/

# Create non-root runtime user and pre-create writable directories before dropping privileges
RUN addgroup --system popintel \
    && adduser --system --ingroup popintel popintel \
    && mkdir -p /app/data/processed /app/artifacts/models /app/.cache/fastembed \
    && chown -R popintel:popintel /app /app/data/processed /app/artifacts /app/.cache

USER popintel

EXPOSE 8000 8501

HEALTHCHECK --interval=30s --timeout=5s --start-period=20s --retries=3 \
    CMD ["python", "-c", "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=3)"]

CMD ["popintel", "serve", "--host", "0.0.0.0", "--port", "8000"]
