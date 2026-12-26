FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

WORKDIR /app

COPY pyproject.toml README.md LICENSE ./
COPY src ./src

RUN pip install --upgrade pip && pip install . \
    && useradd --create-home --shell /bin/bash idsuser \
    && chown -R idsuser:idsuser /app

USER idsuser

ENTRYPOINT ["netflow-ids"]
CMD ["demo", "--output-dir", "/tmp/netflow-ids-out"]
