"""Serve the built demo and API from one local address."""
from pathlib import Path
from fastapi.staticfiles import StaticFiles
from .server import app

build = Path(__file__).resolve().parents[1] / 'dist'
if not (build / 'index.html').exists():
    raise RuntimeError('Missing frontend build. Run npm install and npm run build in tools/draw first.')
app.mount('/', StaticFiles(directory=build, html=True), name='draw-preview')
