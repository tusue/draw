"""Local demo server. Serves every CSV under the selected folder, or synthetic demonstration data only."""
import json
import os
import string
import warnings
from collections import OrderedDict
from pathlib import Path
from threading import Lock

import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException, Query

from fastapi.responses import FileResponse

from .monitor import OUTPUT, SELECTED_OUTPUT, overlay
from .conditions import HEALTH_PHASES, classify
from .csv_columns import CSV_SUFFIXES, read_column_map
from .monitor_conditions import SELECTED_PHASES, classify as classify_monitoring
from .series import build_series
from .filtering import normalize_filter_config, filter_hash

app = FastAPI()
# Seed new tabs from the existing local configuration.
state_file = Path(__file__).resolve().parents[1] / 'local_state.json'

def _load_saved_dir() -> Path | None:
    try:
        saved = json.loads(state_file.read_text(encoding='utf-8')).get('data_dir')
        target = Path(saved) if isinstance(saved, str) and saved else None
        return target if target is not None and target.is_dir() else None
    except (OSError, ValueError):
        return None

_default_dir = _load_saved_dir() or (Path(os.environ['DRAW_DATA_DIR']) if os.environ.get('DRAW_DATA_DIR') else None)
_csv_encoding = os.environ.get('DRAW_CSV_ENCODING', 'utf-8-sig')
_map_path = os.environ.get('DRAW_COLUMN_MAP')
_column_map = read_column_map(Path(_map_path)) if _map_path else {}


def read_frame(path, **kwargs):
    frame = pd.read_csv(path, encoding=_csv_encoding, **kwargs)
    displaced = [
        target for source, target in _column_map.items()
        if source != target and source in frame and target not in _column_map
    ]
    return frame.drop(columns=displaced, errors='ignore').rename(columns=_column_map)
# Parsed frames are large (~10 MB per flight file at 16 Hz), so keep only a few recent ones.
FRAME_CACHE_LIMIT = 8
_frames: OrderedDict[str, tuple[int, pd.DataFrame]] = OrderedDict()
_frame_lock = Lock()
_header_cache: dict[str, tuple[int, list[str]]] = {}
TIME_COLUMN_CANDIDATES = {'time', '时间', '时间戳', 'timestamp', '时刻', '采样时刻', 't_s', 't'}


def time_candidates(columns) -> list[str]:
    return [column for column in columns if str(column).lower() in TIME_COLUMN_CANDIDATES]


def columns_of(path: Path) -> list[str]:
    """Read only the header so the file list can mark files that have a time column."""
    key = str(path)
    try:
        mtime = path.stat().st_mtime_ns
    except OSError:
        return []
    cached = _header_cache.get(key)
    if cached is not None and cached[0] == mtime:
        return cached[1]
    try:
        columns = read_frame(path, nrows=0).columns.tolist()
    except Exception:
        columns = []
    _header_cache[key] = (mtime, columns)
    return columns


def estimate_sample_rate(frame: pd.DataFrame, column: str) -> float | None:
    """Average sampling rate implied by a time column, used to prefill frequency-filter Hz."""
    values = frame[column].iloc[:5000]
    try:
        if pd.api.types.is_numeric_dtype(values):
            numbers = pd.to_numeric(values, errors='coerce').dropna().to_numpy(dtype=float)
            diffs = np.diff(numbers)
        else:
            texts = values.astype(str)
            deltas = pd.to_timedelta(texts, errors='coerce')
            if deltas.notna().all():
                diffs = np.diff(deltas.dt.total_seconds().to_numpy())
            else:
                with warnings.catch_warnings():
                    warnings.simplefilter('ignore', UserWarning)
                    datetimes = pd.to_datetime(texts, errors='coerce')
                if datetimes.notna().all():
                    if getattr(datetimes.dt, 'tz', None) is not None:
                        datetimes = datetimes.dt.tz_convert('UTC').dt.tz_localize(None)
                    millis = datetimes.astype('datetime64[ms]').astype('int64').to_numpy()
                    diffs = np.diff(millis) / 1000.0
                else:
                    return None
    except (TypeError, ValueError, OverflowError):
        return None
    diffs = diffs[np.isfinite(diffs) & (diffs > 0)]
    if not diffs.size:
        return None
    # Mean, not median: timestamps rounded to 0.062/0.063 s alternate, and the median picks
    # one of them (15.87 Hz) while the true rate is 16 Hz.
    rate = 1.0 / float(np.mean(diffs))
    return round(rate, 3) if np.isfinite(rate) and rate > 0 else None


def resolve_dir(path: object) -> Path:
    if not isinstance(path, str) or not path.strip():
        raise HTTPException(status_code=422, detail='请提供目录路径')
    target = Path(path).expanduser()
    try:
        if not target.is_dir():
            raise HTTPException(status_code=422, detail=f'目录不存在或不可访问: {path}')
        return target.resolve()
    except OSError as exc:
        raise HTTPException(status_code=422, detail=f'目录不存在或不可访问: {path} ({exc})') from exc


def request_dir(data_dir: str | None) -> Path | None:
    if data_dir is None:
        return _default_dir
    return resolve_dir(data_dir) if data_dir else None


def csv_files(data_dir: Path | None) -> list[Path]:
    """All CSV files anywhere under the data folder, sorted by relative path; the list position is the file id."""
    if data_dir is None:
        return []
    try:
        files = [p for p in data_dir.rglob('*')
                 if p.suffix.lower() in CSV_SUFFIXES and _safe_is_file(p)]
    except OSError as exc:
        raise HTTPException(status_code=422, detail=f'数据目录不可读: {data_dir} ({exc})') from exc
    return sorted(files, key=lambda p: (p.relative_to(data_dir).as_posix().lower(), p.name.lower()))


def file_payload(data_dir: Path | None) -> dict:
    if data_dir is None:
        return {'demo': True, 'dir': None, 'files': [{'id': 1, 'name': '合成演示数据', 'has_time': True}]}
    files = []
    for index, path in enumerate(csv_files(data_dir)):
        files.append({'id': index + 1, 'name': path.relative_to(data_dir).as_posix(),
                      'has_time': bool(time_candidates(columns_of(path)))})
    return {'demo': False, 'dir': str(data_dir), 'files': files}


def get_frame(file_id: int, data_dir: Path | None) -> pd.DataFrame:
    """Load (and cache until mtime changes) the frame behind one file id."""
    if data_dir is None:
        if file_id != 1:
            raise HTTPException(status_code=404, detail='演示模式只有一个数据文件')
        return pd.DataFrame({'time': np.arange(401) / 10, 'HYD_PRESSURE_PSI': 4000 + 300 * np.sin(np.arange(401) / 30)})
    files = csv_files(data_dir)
    if not 1 <= file_id <= len(files):
        raise HTTPException(status_code=404, detail='文件不存在，请刷新文件列表')
    path = files[file_id - 1]
    key = str(path)
    try:
        mtime = path.stat().st_mtime_ns
    except OSError as exc:
        raise HTTPException(status_code=422, detail=f'无法读取 {path.name}: {exc}') from exc
    with _frame_lock:
        cached = _frames.get(key)
        if cached is not None and cached[0] == mtime:
            _frames.move_to_end(key)
            return cached[1]
    try:
        frame = read_frame(path)
    except Exception as exc:
        raise HTTPException(status_code=422, detail=f'读取 {path.name} 失败: {exc}') from exc
    with _frame_lock:
        _frames[key] = (mtime, frame)
        _frames.move_to_end(key)
        while len(_frames) > FRAME_CACHE_LIMIT:
            _frames.popitem(last=False)
    return frame


def run(file_id, columns, comparisons=None, time_column=None, limit=4000, sampling='peak', data_dir=None):
    try:
        result = build_series(get_frame(file_id, request_dir(data_dir)), columns, comparisons, time_column, limit, sampling)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    result['id'] = file_id
    return result


@app.get('/api/browse')
def browse(path: str | None = None):
    """List one level of subdirectories so the UI can pick the data folder. Read-only local browsing."""
    if not path:
        if os.name == 'nt':
            roots = [{'name': f'{d}:\\', 'path': f'{d}:\\', 'csv': False} for d in string.ascii_uppercase if Path(f'{d}:\\').is_dir()]
        else:
            roots = [{'name': '/', 'path': '/', 'csv': False}]
        return {'path': None, 'parent': None, 'dirs': roots}
    target = resolve_dir(path)
    try:
        children = sorted((p for p in target.iterdir() if _safe_is_dir(p)), key=lambda p: p.name.lower())
    except OSError as exc:
        raise HTTPException(status_code=422, detail=f'目录不可读: {target} ({exc})') from exc
    dirs = []
    for child in children:
        dirs.append({'name': child.name, 'path': str(child), 'csv': has_csv(child)})
    parent = None if target.parent == target else str(target.parent)
    return {'path': str(target), 'parent': parent, 'dirs': dirs}


def _safe_is_dir(path: Path) -> bool:
    try:
        return path.is_dir()
    except OSError:
        return False


def _safe_is_file(path: Path) -> bool:
    try:
        return path.is_file()
    except OSError:
        return False


def has_csv(root: Path, cap: int = 20000) -> bool:
    """Whether any CSV exists under root (matching the recursive file list), with a scan cap so
    browsing huge system folders stays responsive."""
    try:
        candidates = (path for path in root.rglob('*') if path.suffix.lower() in CSV_SUFFIXES)
        for index, entry in enumerate(candidates):
            if index >= cap:
                return False
            if _safe_is_file(entry):
                return True
    except OSError:
        return False
    return False


@app.post('/api/data_dir')
def set_data_dir(body: dict):
    return file_payload(resolve_dir(body.get('path')))


@app.get('/api/files')
def files(data_dir: str | None = None):
    return file_payload(request_dir(data_dir))


@app.get('/api/data/files/{file_id}/metadata')
def metadata(file_id: int, data_dir: str | None = None):
    directory = request_dir(data_dir)
    frame = get_frame(file_id, directory)
    candidates = time_candidates(frame.columns)
    rate = estimate_sample_rate(frame, candidates[0]) if candidates else None
    conditions = classify(csv_files(directory)[file_id - 1], frame, rate,
                          allow_other_names=True) if directory else None
    return {'id': file_id, 'conditions': conditions, 'columns': frame.select_dtypes(include='number').columns.tolist(),
            'all_columns': frame.columns.tolist(), 'time_candidates': candidates,
            'sample_rate_hz': rate,
            'total_rows': len(frame), 'demo': directory is None}


@app.get('/api/data/files/{file_id}/monitoring')
def monitoring(file_id: int, data_dir: str | None = None):
    directory = request_dir(data_dir)
    frame = get_frame(file_id, directory)
    return classify_monitoring(csv_files(directory)[file_id - 1], frame) if directory else None


@app.get('/api/data/files/{file_id}/detection')
def detection(file_id: int, data_dir: str | None = None):
    directory = request_dir(data_dir)
    if directory is None:
        return None
    frame = get_frame(file_id, directory)
    path = csv_files(directory)[file_id - 1]
    rate = estimate_sample_rate(frame, 'T') if 'T' in frame else None
    original = classify(path, frame, rate, allow_other_names=True)
    if original is None or 'notice' in original:
        return original
    selected = [s for s in original['phase'] if s['label'] in (*SELECTED_PHASES, *HEALTH_PHASES)]
    replay_spans = [s for s in selected if s['label'] in SELECTED_PHASES]
    return dict(phase=selected, injected=original['injected'],
                monitoring=overlay(path, SELECTED_OUTPUT, replay_spans))


@app.get('/api/data/files/{file_id}/series')
def series(file_id: int, columns: str, time_column: str | None = None, limit: int = Query(4000, ge=2), sampling: str = 'peak', data_dir: str | None = None):
    return run(file_id, columns.split(','), time_column=time_column, limit=limit, sampling=sampling, data_dir=data_dir)


@app.post('/api/data/files/{file_id}/series/filter')
def filtered(file_id: int, body: dict, data_dir: str | None = None):
    return run(file_id, body.get('columns', []), body.get('comparisons'), body.get('time_column'), body.get('limit', 4000), body.get('sampling', 'peak'), data_dir)


@app.post('/api/filter-presets/validate')
def validate(body: dict):
    try:
        config = normalize_filter_config(body)
        return {'filter_config': config, 'config_hash': filter_hash(config)}
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


@app.get('/api/monitor/reports/{report}')
def monitor_report(report: str, scheme: str = 'five'):
    feature_reports = {'time-frequency':'十工况时频复核.html', 'flight-scores':'分工况航次分数图.html'}
    if scheme == 'ten' and report in feature_reports:
        path = SELECTED_OUTPUT.with_name('whole十工况时频预警') / feature_reports[report]
        if path.is_file():
            return FileResponse(path, media_type='text/html')
        raise HTTPException(status_code=404, detail='请先生成本机十工况时频回放')
    folders = {'ten': SELECTED_OUTPUT, 'five': OUTPUT}
    names = {'trend': '跨航次趋势.html', 'events': '逐事件明细.csv', 'coverage': '跨航次指标.csv'}
    path = folders[scheme] / names[report] if report in names and scheme in folders else None
    if path is None or not path.is_file():
        raise HTTPException(status_code=404, detail='找不到回放报告')
    if report == 'trend':
        return FileResponse(path, media_type='text/html')
    return FileResponse(path, media_type='text/csv', filename=path.name)
