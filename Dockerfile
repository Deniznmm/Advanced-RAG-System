FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1
WORKDIR /app

COPY pyproject.toml README.md ./
COPY src ./src
ARG EXTRAS="stores,pdf,api"
RUN pip install -e ".[${EXTRAS}]"

COPY configs ./configs
COPY data ./data

EXPOSE 8000
HEALTHCHECK CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8000/health')"
CMD ["uvicorn", "scholarrag.api.server:app", "--host", "0.0.0.0", "--port", "8000"]
