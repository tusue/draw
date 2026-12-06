"""Serve the built demo and API from one local address."""
from pathlib import Path
import os
from fastapi.staticfiles import StaticFiles
from .server import app

build = Path(__file__).resolve().parents[1] / 'dist'
if not (build / 'index.html').exists():
    raise RuntimeError('Missing frontend build. Run npm install and npm run build in tools/draw first.')
reports = os.environ.get('DRAW_REPORT_DIR')
if reports:
    app.mount('/reports', StaticFiles(directory=reports, html=True), name='draw-reports')
app.mount('/', StaticFiles(directory=build, html=True), name='draw-preview')
