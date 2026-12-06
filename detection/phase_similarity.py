"""Compare delayed N_TC with K1 and K2 within each phase of one local CSV."""

import argparse
from bisect import bisect_left
import csv
from datetime import time
import json
import math
from pathlib import Path
from statistics import StatisticsError, correlation, median

if __package__:
    from .similarity_report import write_report
else:
    from similarity_report import write_report


CHANNELS = ("K1", "K2", "N_TC")
PHASES = ("顺序启动", "起飞前热身")
LAG_SECONDS = 2.0


def clock_seconds(value):
    stamp = time.fromisoformat(value)
    if stamp.tzinfo is not None:
        raise ValueError("时间戳必须使用本地时间")
    return stamp.hour * 3600 + stamp.minute * 60 + stamp.second + stamp.microsecond / 1e6


def read_telemetry(path, encoding):
    timestamps = []
    signals = {channel: [] for channel in CHANNELS}
    day_offset = 0.0
    with path.open(encoding=encoding, newline="") as source:
        rows = csv.DictReader(source)
        missing = {"T", *CHANNELS} - set(rows.fieldnames or ())
        if missing:
            raise ValueError(f"{path} 缺少列 {', '.join(sorted(missing))}")
        for row in rows:
            try:
                timestamp = clock_seconds(row["T"]) + day_offset
                values = [float(row[channel]) for channel in CHANNELS]
                if not all(map(math.isfinite, values)):
                    raise ValueError("信号值必须是有限数字")
                if timestamps and timestamp < timestamps[-1] - 43200:
                    day_offset += 86400
                    timestamp += 86400
                if timestamps and timestamp <= timestamps[-1]:
                    raise ValueError("时间戳必须严格递增")
            except (TypeError, ValueError) as error:
                raise ValueError(f"{path} 第 {rows.line_num} 行：{error}") from error
            timestamps.append(timestamp)
            for channel, value in zip(CHANNELS, values):
                signals[channel].append(value)
    if len(timestamps) < 2:
        raise ValueError(f"{path} 至少需要两条记录")
    origin = timestamps[0]
    return [stamp - origin for stamp in timestamps], signals


def interpolate(timestamps, values, target, max_gap):
    right = bisect_left(timestamps, target)
    for index in (right, right - 1):
        if 0 <= index < len(timestamps) and abs(timestamps[index] - target) < 1e-8:
            return values[index]
    if right == 0 or right == len(timestamps):
        raise ValueError(f"缺少相对时间 {target:.6f} 秒处的数据")
    gap = timestamps[right] - timestamps[right - 1]
    if max_gap is not None and gap > max_gap:
        raise ValueError(f"相对时间 {target:.6f} 秒处的插值间隔 {gap:.6f} 秒超限")
    fraction = (target - timestamps[right - 1]) / gap
    return values[right - 1] + fraction * (values[right] - values[right - 1])


def phase_curves(telemetry, bounds, points, max_gap):
    timestamps, signals = telemetry
    start, end = bounds
    targets = [start + (end - start) * index / (points - 1) for index in range(points)]
    curves = {}
    for channel in CHANNELS:
        offset = LAG_SECONDS if channel == "N_TC" else 0.0
        try:
            curves[channel] = [
                interpolate(timestamps, signals[channel], target + offset, max_gap)
                for target in targets
            ]
        except ValueError as error:
            raise ValueError(f"{channel}：{error}") from error
    return curves


def similarity(left, right):
    try:
        return max(-1.0, min(1.0, correlation(left, right)))
    except StatisticsError:
        return None


def median_ratio(left, right):
    ratios = []
    for numerator, denominator in zip(left, right):
        if math.isfinite(numerator) and math.isfinite(denominator) and denominator != 0:
            value = float(numerator) / float(denominator)
            if math.isfinite(value):
                ratios.append(value)
    return median(ratios) if ratios else None


def phase_bounds(parser, startup, warmup):
    start, startup_end = startup
    warmup_start, end = warmup
    if not all(map(math.isfinite, (*startup, *warmup))) or not (
        0 <= start < startup_end <= warmup_start < end
    ):
        parser.error("阶段应按顺序启动、起飞前热身排列，阶段时长须为正且不能重叠")
    return startup, warmup


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="待分析 CSV")
    for phase in ("startup", "warmup"):
        parser.add_argument(
            f"--{phase}", type=float, nargs=2, metavar=("START", "END"),
            help="起止时间，以 CSV 首条记录为零点，单位为秒",
        )
    parser.add_argument("--demo-windows", action="store_true", help="使用未标定的 0–2 秒和 2–4 秒验证流程")
    parser.add_argument("--points", type=int, default=256, help="每阶段等距比较点数")
    parser.add_argument("--max-gap", type=float, help="允许插值跨越的最大采样间隔，单位为秒")
    parser.add_argument("--report", type=Path, help="生成独立的本地 HTML 图表报告")
    parser.add_argument("--encoding", default="utf-8-sig", help="CSV 文件编码")
    args = parser.parse_args()
    if args.points < 2:
        parser.error("--points 最少为 2")
    if args.max_gap is not None and (not math.isfinite(args.max_gap) or args.max_gap <= 0):
        parser.error("--max-gap 必须是有限正数")
    if args.demo_windows:
        if args.startup is not None or args.warmup is not None:
            parser.error("--demo-windows 不能和阶段时间窗同时使用")
        windows = ((0, 2), (2, 4))
    else:
        if args.startup is None or args.warmup is None:
            parser.error("请提供 --startup 和 --warmup 的起止时间")
        windows = phase_bounds(parser, args.startup, args.warmup)

    try:
        if args.report is not None and (
            args.report.suffix.lower() != ".html" or args.report.exists()
        ):
            raise ValueError("--report 需要一个尚未存在的 .html 文件路径")
        telemetry = read_telemetry(args.source, args.encoding)
        results = {}
        comparisons = {}
        for phase, window in zip(PHASES, windows):
            try:
                curves = phase_curves(telemetry, window, args.points, args.max_gap)
            except ValueError as error:
                raise ValueError(f"「{phase}」：{error}") from error
            results[phase] = {
                "window_seconds": window,
                "k1_k2_pearson_r": similarity(curves["K1"], curves["K2"]),
                "median_ratio": {
                    f"{a}/{b}": median_ratio(curves[a], curves[b])
                    for a, b in (("N_TC", "K1"), ("N_TC", "K2"), ("K1", "K2"))
                },
                "pearson_r": {
                    channel: similarity(curves["N_TC"], curves[channel])
                    for channel in ("K1", "K2")
                },
            }
            comparisons[phase] = curves
        if args.report is not None:
            write_report(
                args.report, results, comparisons, args.source.name, LAG_SECONDS, args.demo_windows,
            )
    except (OSError, ValueError, LookupError, csv.Error) as error:
        parser.error(str(error))
    print(json.dumps({
        "n_tc_lag_seconds": LAG_SECONDS, "demo_windows": args.demo_windows, "phases": results,
    }, ensure_ascii=True, indent=2))


if __name__ == "__main__":
    main()
