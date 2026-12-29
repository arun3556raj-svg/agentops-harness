FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    ANALYTICS_DB_PATH=/app/data/analytics.db \
    TRACES_DB_PATH=/app/data/traces.db \
    PORT=7860

WORKDIR /app

RUN useradd -m -u 1000 appuser

COPY requirements.txt .
RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir -r requirements.txt

COPY --chown=appuser:appuser src ./src
COPY --chown=appuser:appuser static ./static
COPY --chown=appuser:appuser evals/v1_cases.json ./evals/v1_cases.json
COPY --chown=appuser:appuser evals/v2_cases.json ./evals/v2_cases.json
COPY --chown=appuser:appuser evals/v2_baseline.json ./evals/v2_baseline.json
COPY --chown=appuser:appuser pyproject.toml README.md ./

RUN mkdir -p /app/data /app/evals/results && chown -R appuser:appuser /app/data /app/evals/results

USER appuser

# Pre-seed the deterministic IPL analytics database inside the image.
RUN python src/v1_seed_db.py

EXPOSE 7860

CMD ["sh", "-c", "uvicorn src.v1_api_server:app --host 0.0.0.0 --port ${PORT:-7860}"]
