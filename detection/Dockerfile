FROM python:3.12-slim AS bytecode

COPY detection/build_bytecode.py /tools/build_bytecode.py
COPY detection/batch_similarity.py detection/phase_similarity.py detection/similarity_report.py /source/detection/
COPY draw/backend/__init__.py draw/backend/conditions.py draw/backend/csv_columns.py draw/backend/filtering.py draw/backend/monitor.py draw/backend/monitor_conditions.py draw/backend/preview.py draw/backend/series.py draw/backend/server.py /source/draw/backend/
RUN python /tools/build_bytecode.py /source /compiled

FROM python:3.12-slim AS runtime

ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUTF8=1 DRAW_DATA_DIR=/input DRAW_REPORT_DIR=/output
WORKDIR /app

COPY detection/requirements-docker.txt /app/requirements.txt
RUN python -m pip install --no-cache-dir -r /app/requirements.txt

COPY --from=bytecode /compiled/ /app/
COPY draw/dist/ /app/draw/dist/
RUN mkdir -p /input /output

EXPOSE 8765
CMD ["python", "-m", "uvicorn", "draw.backend.preview:app", "--host", "0.0.0.0", "--port", "8765"]
