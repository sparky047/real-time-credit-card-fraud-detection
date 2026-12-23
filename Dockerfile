FROM python:3.11-slim
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 && rm -rf /var/lib/apt/lists/*
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY src ./src
COPY dashboard ./dashboard
RUN useradd --create-home app && mkdir -p /app/models /app/data && chown -R app /app/models
ENV PYTHONPATH=/app/src PYTHONUNBUFFERED=1
USER app
