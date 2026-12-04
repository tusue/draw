from typing import Any, Dict
import warnings

import numpy as np
import pandas as pd

TIME_ONLY = r"^\d{1,2}:\d{2}(:\d{2}(\.\d+)?)?$"
DAY_MS = 86_400_000.0


def _to_datetime(values: pd.Series) -> pd.Series:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        return pd.to_datetime(values, errors="coerce")


def _finite_bounds(values: np.ndarray) -> tuple[float, float] | None:
    finite = np.isfinite(values)
    if not finite.any():
        return None
    subset = values[finite]
    return float(subset.min()), float(subset.max())


def sample_indices(values_by_column: list[np.ndarray], total: int, limit: int, sampling: str = "peak") -> np.ndarray:
    """Return source row positions to plot.

    "peak" keeps each bucket's min and max (of the column with the widest normalized swing in
    that bucket) plus both endpoints, so spikes survive downsampling instead of being skipped by
    a fixed stride. "uniform" is the legacy evenly-spaced behaviour.
    """
    limit = min(limit, total)
    if total <= limit:
        return np.arange(total)
    if sampling == "head":
        return np.arange(limit)
    if sampling == "tail":
        return np.arange(total - limit, total)
    if sampling == "uniform":
        return np.linspace(0, total - 1, limit, dtype=int)

    buckets = max(1, (limit - 2) // 2)
    edges = np.linspace(0, total, buckets + 1).astype(int)
    keep = {0, total - 1}
    scales = []
    for values in values_by_column:
        bounds = _finite_bounds(values)
        scales.append(None if bounds is None else bounds[1] - bounds[0])

    for bucket in range(buckets):
        lo, hi = int(edges[bucket]), int(edges[bucket + 1])
        if hi <= lo:
            continue
        best = None
        best_score = -1.0
        for values, scale in zip(values_by_column, scales):
            if scale is None:
                continue
            segment = values[lo:hi]
            finite = np.isfinite(segment)
            if not finite.any():
                continue
            subset = segment[finite]
            score = (subset.max() - subset.min()) / scale if scale > 0 else 0.0
            if score > best_score:
                best_score = score
                best = (segment, finite)
        if best is None:
            keep.add((lo + hi - 1) // 2)
            continue
        segment, finite = best
        positions = np.flatnonzero(finite)
        subset = segment[finite]
        keep.add(lo + int(positions[int(np.argmin(subset))]))
        keep.add(lo + int(positions[int(np.argmax(subset))]))

    ordered = sorted(keep)
    if len(ordered) < limit:  # flat stretches yield a single extreme; fill up to the budget
        existing = set(ordered)
        for position in np.linspace(0, total - 1, limit, dtype=int):
            if len(ordered) >= limit:
                break
            position = int(position)
            if position not in existing:
                ordered.append(position)
                existing.add(position)
        ordered.sort()
    if len(ordered) > limit:  # defensive; bucket math should already stay within limit
        ordered = ordered[: limit - 1] + [ordered[-1]]
    return np.array(ordered, dtype=int)


def _clock_ms(values: np.ndarray) -> np.ndarray:
    """Milliseconds since midnight, shifted by whole days if the clock wraps."""
    output = values.astype(float).copy()
    offset = 0.0
    for index in range(1, len(output)):
        if output[index] + offset < output[index - 1]:
            offset += DAY_MS
        output[index] += offset
    return output


def encode_time(values: pd.Series) -> tuple[list[Any], str]:
    """Turn the time column into x values Plotly can space correctly.

    Returns (x, x_kind) where x_kind is one of clock, datetime, numeric or category.
    clock and datetime use milliseconds so a Plotly date axis can format them.
    """
    if values.empty or values.isna().any():
        return values.astype(str).tolist(), "category"
    if pd.api.types.is_numeric_dtype(values):
        numbers = pd.to_numeric(values, errors="coerce").to_numpy(dtype=float)
        if np.isfinite(numbers).all():
            median = float(np.median(numbers))
            if median > 1e11:  # epoch milliseconds
                return numbers.tolist(), "datetime"
            if median > 1e9:  # epoch seconds
                return (numbers * 1000.0).tolist(), "datetime"
            return numbers.tolist(), "numeric"
        return values.astype(str).tolist(), "category"

    texts = values.astype(str).str.strip()
    if texts.str.fullmatch(TIME_ONLY).all():
        deltas = pd.to_timedelta(texts, errors="coerce")
        if deltas.notna().all():
            return _clock_ms(deltas.dt.total_seconds().to_numpy() * 1000.0).tolist(), "clock"
    try:
        datetimes = _to_datetime(values)
        if datetimes.notna().all():
            if getattr(datetimes.dt, "tz", None) is not None:
                datetimes = datetimes.dt.tz_convert("UTC").dt.tz_localize(None)
            return datetimes.astype("datetime64[ms]").astype("int64").tolist(), "datetime"
    except (TypeError, ValueError, OverflowError):
        pass
    return texts.tolist(), "category"


def build_series(
    frame: pd.DataFrame, columns: list[str], comparisons: list[dict] | None = None,
    time_column: str | None = None, limit: int = 4000, sampling: str = "peak",
) -> Dict[str, Any]:
    """Build raw and independently filtered curves, with optional sampling."""
    from .filtering import apply_filter_chain, normalize_filter_config, filter_hash

    if not columns or len(columns) > 10 or len(set(columns)) != len(columns):
        raise ValueError("请选择 1 到 10 个不同的参数列")
    comparisons = comparisons or []
    if len(comparisons) > 8:
        raise ValueError("一次支持 1 到 8 个滤波对比方案")
    if sampling != "full" and (sampling not in {"head", "tail", "uniform", "peak"} or limit < 2):
        raise ValueError("无效的抽样方式或点数")
    variants = []
    for item in comparisons:
        identifier, name = item.get("id"), item.get("name")
        if not isinstance(identifier, str) or not identifier or len(identifier) > 64:
            raise ValueError("滤波对比方案 ID 无效")
        if not isinstance(name, str) or not name.strip() or len(name.strip()) > 200:
            raise ValueError("滤波对比方案名称须为 1 到 200 个字符")
        if not isinstance(item.get("filter_config"), dict):
            raise ValueError("必须提供滤波配置对象")
        config = normalize_filter_config(item["filter_config"])
        variants.append({"id": identifier, "name": name.strip(), "filter_config": config, "filter_config_hash": filter_hash(config)})
    if len({item["id"] for item in variants}) != len(variants):
        raise ValueError("滤波对比方案 ID 不能重复")

    frame = frame.reset_index(drop=True)
    selected_time = time_column
    missing = [column for column in columns if column not in frame.columns]
    if missing:
        raise ValueError(f"参数列不存在: {', '.join(missing)}")
    if selected_time and selected_time not in frame.columns:
        raise ValueError(f"时间列不存在: {selected_time}")
    if selected_time in columns:
        raise ValueError("时间列不能作为滤波参数列")

    values_by_column = [pd.to_numeric(frame[column], errors="coerce").to_numpy(dtype=float) for column in columns]
    if sampling == "full":
        max_limit = len(frame)
        indices = np.arange(max_limit)
        sampled = frame
    else:
        max_limit = min(limit, 10000)
        indices = sample_indices(values_by_column, len(frame), max_limit, sampling)
        sampled = frame.iloc[indices]
    if selected_time:
        x_values, x_kind = encode_time(sampled[selected_time])
    else:
        x_values, x_kind = indices.tolist(), "index"

    series, issues = [], []
    for column, values in zip(columns, values_by_column):
        raw = values[indices]
        series.append({"column": column, "x": x_values,
                       "y": [float(value) if np.isfinite(value) else None for value in raw],
                       "comparison_id": None, "comparison_name": "原始数据"})
        for variant in variants:
            try:
                # Do not apply legacy model smoothing to analysis curves.
                filtered = apply_filter_chain(values, variant["filter_config"], filename=column)
                series.append({"column": column, "x": x_values, "y": [float(v) if np.isfinite(v) else None for v in filtered[indices]],
                               "comparison_id": variant["id"], "comparison_name": variant["name"]})
            except ValueError as exc:
                issues.append({"column": column, "comparison_id": variant["id"], "comparison_name": variant["name"], "message": str(exc)})
    return {"id": 1, "columns": columns, "time_column": selected_time, "x_kind": x_kind,
            "sampling": sampling, "limit": max_limit, "total_rows": len(frame),
            "indices": indices.tolist(), "series": series, "comparisons": variants, "issues": issues}
