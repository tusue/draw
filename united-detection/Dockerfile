FROM python:3.13-slim-bookworm
WORKDIR /app
ENV MPLBACKEND=Agg PYTHONUNBUFFERED=1 MALLOC_ARENA_MAX=2 ONEDNN_PRIMITIVE_CACHE_CAPACITY=32
RUN apt-get update && apt-get install -y --no-install-recommends fonts-noto-cjk && rm -rf /var/lib/apt/lists/*
RUN python -m pip install --no-cache-dir torch==2.7.1 --index-url https://download.pytorch.org/whl/cpu
RUN python -m pip install --no-cache-dir pandas scipy matplotlib
COPY draw/backend/conditions.py draw/backend/csv_columns.py draw/backend/
COPY united-detection/experiment.py united-detection/models.py united-detection/report.py united-detection/
RUN python /app/united-detection/experiment.py --help > /dev/null
ENTRYPOINT ["python", "/app/united-detection/experiment.py"]
