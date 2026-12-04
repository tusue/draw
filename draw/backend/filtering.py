"""Portable, deterministic offline filtering shared by training and inference."""
from __future__ import annotations

import hashlib
import json
import math

import numpy as np
from scipy import signal, ndimage


KINDS = {
    "moving_average": {"window"}, "median": {"window"},
    "savgol": {"window", "polyorder"}, "lowpass": {"order", "cutoff_hz"},
    "highpass": {"order", "cutoff_hz"},
    "bandpass": {"order", "low_hz", "high_hz"}, "notch": {"frequency_hz", "quality_factor"},
}


def normalize_filter_config(config=None):
    if config is None:
        config = {"enabled": False}
    if not isinstance(config, dict) or set(config) - {"schema_version", "enabled", "sample_rate_hz", "steps"}:
        raise ValueError("滤波配置必须是对象，且不能含未知字段")
    if config.get("schema_version", "1.0") != "1.0":
        raise ValueError("不支持的滤波配置版本")
    enabled = config.get("enabled", False)
    if not isinstance(enabled, bool):
        raise ValueError("enabled 必须为布尔值")
    rate = config.get("sample_rate_hz")
    if rate is not None:
        rate = _number(rate, "采样率 Hz")
    steps = config.get("steps", [])
    if not isinstance(steps, list) or len(steps) > 32:
        raise ValueError("滤波步骤必须为列表，最多 32 步")
    result = []
    for index, step in enumerate(steps, 1):
        prefix = f"滤波步骤 {index}"
        if not isinstance(step, dict) or set(step) - {"type", "enabled", "params"}:
            raise ValueError(f"{prefix}: 无效步骤")
        kind = step.get("type")
        if not isinstance(kind, str) or kind not in KINDS:
            raise ValueError(f"{prefix}: 不支持的滤波器")
        active = step.get("enabled", True)
        if not isinstance(active, bool):
            raise ValueError(f"{prefix}: enabled 必须为布尔值")
        params = step.get("params", {})
        if not isinstance(params, dict) or set(params) != KINDS[kind]:
            raise ValueError(f"{prefix} ({kind}): 参数应为 {sorted(KINDS[kind])}")
        # Keep finite, structurally valid draft parameters when a chain/step is
        # disabled. Only executable steps need valid windows and frequencies.
        executing = enabled and active
        p = {key: _number(value, f"{prefix} {key}", positive=executing and key != "polyorder") for key, value in params.items()}
        if not executing:
            # Preserve the canonical representation (and hash) of existing
            # saved configurations while allowing unfinished numeric drafts.
            for key in ("window", "polyorder", "order"):
                if key in p and p[key].is_integer():
                    p[key] = int(p[key])
            result.append({"type": kind, "enabled": active, "params": p})
            continue
        for key in ("window", "polyorder", "order"):
            if key in p:
                if p[key] != int(p[key]) or p[key] < (0 if key == "polyorder" else 1):
                    raise ValueError(f"{prefix}: {key} 必须为有效整数")
                p[key] = int(p[key])
        if "window" in p and (p["window"] % 2 != 1 or p["window"] > 100001):
            raise ValueError(f"{prefix}: 窗口必须为不超过 100001 的正奇数")
        if kind == "savgol" and p["polyorder"] >= p["window"]:
            raise ValueError(f"{prefix}: 多项式阶数必须小于窗口")
        if "order" in p and p["order"] > 20:
            raise ValueError(f"{prefix}: 滤波阶数必须在 1 到 20")
        if kind in {"lowpass", "highpass", "bandpass", "notch"}:
            if rate is None or rate <= 0:
                raise ValueError(f"{prefix}: 频域滤波需手动填写大于 0 的原始采样率 Hz")
            for key in KINDS[kind] - {"order", "quality_factor"}:
                if not 0 < p[key] < rate / 2:
                    raise ValueError(f"{prefix}: {key} 必须在 (0, Nyquist={rate / 2:g} Hz)")
            if kind == "bandpass" and p["low_hz"] >= p["high_hz"]:
                raise ValueError(f"{prefix}: 带通下限必须小于上限")
        result.append({"type": kind, "enabled": active, "params": p})
    if enabled and not any(step["enabled"] for step in result):
        raise ValueError("启用滤波时至少需要一个启用的步骤")
    return {"schema_version": "1.0", "enabled": enabled, "sample_rate_hz": rate, "steps": result}


def _number(value, label, positive=False):
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ValueError(f"{label} 必须为有限数字")
    if positive and value <= 0:
        raise ValueError(f"{label} 必须大于 0")
    return float(value)


def filter_hash(config=None):
    return hashlib.sha256(json.dumps(normalize_filter_config(config), sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def apply_filter_chain(values, config=None, *, filename="sequence"):
    cfg = normalize_filter_config(config)
    values = np.asarray(values, dtype=np.float32)
    if values.ndim != 1 or not values.size or not np.isfinite(values).all():
        raise ValueError(f"{filename}: 主变量必须是非空有限一维序列")
    if not cfg["enabled"]:
        return values.copy()
    output = values.astype(np.float64)
    for index, step in enumerate(cfg["steps"], 1):
        if not step["enabled"]:
            continue
        kind, p = step["type"], step["params"]
        try:
            if "window" in p and p["window"] > len(output):
                raise ValueError(f"窗口 {p['window']} 超过序列长度 {len(output)}")
            if kind == "moving_average":
                output = ndimage.uniform_filter1d(output, p["window"], mode="nearest")
            elif kind == "median":
                output = ndimage.median_filter(output, size=p["window"], mode="nearest")
            elif kind == "savgol":
                output = signal.savgol_filter(output, p["window"], p["polyorder"], mode="interp")
            elif kind == "notch":
                b, a = signal.iirnotch(p["frequency_hz"], p["quality_factor"], fs=cfg["sample_rate_hz"])
                output = signal.filtfilt(b, a, output)
            else:
                cutoff = [p["low_hz"], p["high_hz"]] if kind == "bandpass" else p["cutoff_hz"]
                sos = signal.butter(p["order"], cutoff, btype=kind, fs=cfg["sample_rate_hz"], output="sos")
                output = signal.sosfiltfilt(sos, output)
            if not np.isfinite(output).all() or np.max(np.abs(output)) > np.finfo(np.float32).max:
                raise ValueError("滤波输出包含非有限值或溢出")
        except (ValueError, OverflowError) as error:
            raise ValueError(f"{filename}: 滤波步骤 {index} ({kind}): {error}") from error
    return output.astype(np.float32)
