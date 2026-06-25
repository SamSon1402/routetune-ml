FROM python:3.11-slim

ENV PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 POETRY_VIRTUALENVS_CREATE=false
WORKDIR /app
RUN pip install --no-cache-dir poetry==1.8.3
COPY pyproject.toml ./
RUN poetry install --no-root --only main
COPY src ./src
COPY scripts ./scripts
RUN poetry install --only main && python scripts/train.py   # bake fitted artifacts

EXPOSE 8080
CMD ["python", "-m", "routetune.mcp_server", "--transport", "sse", "--port", "8080"]
