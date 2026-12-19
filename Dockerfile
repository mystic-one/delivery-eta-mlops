FROM python:3.15-slim AS builder

ENV VIRTUAL_ENV=/opt/venv
RUN python -m venv $VIRTUAL_ENV
ENV PATH="$VIRTUAL_ENV/bin:$PATH"

COPY requirements-serve.txt .
RUN pip install --no-cache-dir -r requirements-serve.txt

FROM python:3.15-slim AS runtime
ENV VIRTUAL_ENV=/opt/venv
ENV PYTHONDONTWRITEBYTECODE=1
ENV PYTHONUNBUFFERED=1
ENV PATH="$VIRTUAL_ENV/bin:$PATH"
ENV AWS_REGION=ap-southeast-2
ENV MODEL_PATH=/app/artifacts/champion/model.skops
ENV MODEL_VERSION="1"

RUN groupadd --system --gid 10001 appgroup && \
    useradd --system --uid 10001 --gid appgroup --shell /usr/sbin/nologin --create-home appuser

WORKDIR /app
COPY --from=builder $VIRTUAL_ENV $VIRTUAL_ENV

COPY --chown=appuser:appgroup api/ /app/api/
COPY --chown=appuser:appgroup artifacts/champion/model.skops /app/artifacts/champion/model.skops
USER appuser

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=15s --retries=3 \
  CMD ["python", "-c", "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health')"]
CMD ["uvicorn", "api.main:app", "--host", "0.0.0.0", "--port", "8000"]