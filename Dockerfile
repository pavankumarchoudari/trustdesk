# One container runs everything: FastAPI app + in-process MCP server + SQLite.
FROM python:3.12-slim

# Don't write .pyc files; show logs immediately.
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONPATH=/app/src:/app \
    TRUSTDESK_DB=/tmp/trustdesk.db \
    CHECKPOINT_DB=/tmp/checkpoints.db \
    PORT=8000

WORKDIR /app

# Install libraries first: Docker caches this layer, so code changes rebuild fast.
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY src ./src
COPY data ./data
COPY evals ./evals

# Run as a normal user, not root.
RUN useradd --create-home app
USER app

EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s CMD python -c "import urllib.request,os; urllib.request.urlopen(f'http://localhost:{os.environ[\"PORT\"]}/health')"

# Render (and most hosts) tell the app which port to use through $PORT.
CMD ["sh", "-c", "uvicorn trustdesk.app:app --host 0.0.0.0 --port ${PORT}"]
