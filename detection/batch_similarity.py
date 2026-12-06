"""Plot one point per local CSV per phase."""

import argparse
from html import escape
from pathlib import Path
import sys

import numpy as np
import pandas as pd

if __package__:
    from .phase_similarity import LAG_SECONDS, median_ratio, similarity
else:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from phase_similarity import LAG_SECONDS, median_ratio, similarity

from draw.backend.conditions import HEALTH_PHASES, classify
from draw.backend.csv_columns import CSV_SUFFIXES, read_column_map


def load_classified(source, encoding, column_map):
    frame = pd.read_csv(source, encoding=encoding, usecols=list(column_map)).rename(columns=column_map)
    clock = pd.to_timedelta(frame["T"], errors="coerce").dt.total_seconds().to_numpy()
    if len(clock) < 2 or not np.isfinite(clock).all():
        raise ValueError("缺少有效时间戳")
    days = np.r_[0, np.cumsum(np.diff(clock) < -43200)]
    timestamps = clock - clock[0] + days * 86400
    intervals = np.diff(timestamps)
    if (intervals <= 0).any():
        raise ValueError("时间戳必须严格递增")
    rate = round(1 / float(intervals[:4999].mean()), 3)
    result = classify(source, frame, rate, allow_other_names=True)
    if not result or "phase" not in result:
        raise ValueError(result.get("notice", "无法识别工况") if result else "无法识别工况")
    signals = frame[["K1", "K2", "N_TC", "H_p"]].apply(pd.to_numeric, errors="coerce").to_numpy()
    return timestamps, signals, result["phase"]


def score_phase(timestamps, signals, spans, phase):
    selected = [span for span in spans if span["label"] == phase]
    if not selected:
        return None, None, (None,) * 4, "现有算法未识别到该阶段", ""
    windows = "；".join(f'{span["first"]}–{span["last"]}' for span in selected)
    rows = np.concatenate([np.arange(span["start"], span["end"] + 1) for span in selected])
    delayed_times = timestamps[rows] + LAG_SECONDS
    cooler = np.interp(delayed_times, timestamps, signals[:, 2], right=np.nan)
    scores = []
    notes = []
    for index, channel in enumerate(("K1", "K2")):
        values = signals[rows, index]
        valid = np.isfinite(values) & np.isfinite(cooler)
        if np.count_nonzero(valid) < 2:
            scores.append(None)
            notes.append(f"{channel}：对齐后有效点不足")
            continue
        score = similarity(values[valid], cooler[valid])
        scores.append(score)
        if score is None:
            notes.append(f"{channel}：对齐后有恒定信号")
    k1, k2 = signals[rows, 0], signals[rows, 1]
    paired = np.isfinite(k1) & np.isfinite(k2)
    direct = similarity(k1[paired], k2[paired]) if paired.sum() >= 2 else None
    metrics = (direct, median_ratio(cooler, k1), median_ratio(cooler, k2), median_ratio(k1, k2))
    return *scores, metrics, "；".join(notes), windows


def format_score(value):
    return "数据不足" if value is None else f"{50 * (value + 1):.1f}"


def bar_chart(rows, channel):
    spacing = 22
    width = max(405, 76 + spacing * len(rows))
    left, right = 53, width - 14
    marks, ticks = [], []
    for index, (name, k1, k2, metrics, error, windows) in enumerate(rows, 1):
        value = k1 if channel == "K1" else k2
        x = left + (right - left) * (index - 0.5) / len(rows)
        label = escape(f"{index:02d}. {name} | {channel} {format_score(value)}"
                       + (f" | {windows}" if windows else "") + (f" | {error}" if error else ""))
        attributes = f'tabindex="0" aria-label="{label}"'
        if value is None or value == -1:
            y = 207 if value is None else 168
            kind = "missing" if value is None else "zero"
            mark = f'<line class="{kind}" x1="{x-6:.2f}" x2="{x+6:.2f}" y1="{y}" y2="{y}"'
            tag = "line"
        else:
            height = (value + 1) * 69
            mark = f'<rect class="valid" x="{x-6:.2f}" y="{168-height:.2f}" width="12" height="{height:.2f}"'
            tag = "rect"
        marks.append(
            f'{mark} {attributes}><title>{label}</title></{tag}>'
        )
        ticks.append(f'<text x="{x:.2f}" y="236" text-anchor="middle">{index:02d}</text>')
    return f"""
    <figure><figcaption>{channel} 健康值</figcaption>
      <div class="chart-scroll">
        <svg viewBox="0 0 {width} 262" style="min-width:{width}px" role="group"
             aria-label="按文件编号展示 {channel} 健康值，满分 100">
          <rect class="lane" x="{left}" y="193" width="{right - left}" height="27"/>
          <path class="axes" d="M{left} 30H{right} M{left} 99H{right} M{left} 168H{right} M{left} 30V168"/>
          <text x="46" y="34" text-anchor="end">100</text>
          <text x="46" y="103" text-anchor="end">50</text>
          <text x="46" y="172" text-anchor="end">0</text>
          <text x="46" y="211" text-anchor="end">无分数</text>
          {''.join(ticks)}
          <text x="{(left + right) / 2}" y="257" text-anchor="middle">文件编号</text>
          {''.join(marks)}
        </svg>
      </div>
    </figure>
    """


def write_batch_report(destination, batch):
    panels = []
    for phase in HEALTH_PHASES:
        rows = batch[phase]
        table_rows = []
        for index, (name, k1, k2, metrics, status, windows) in enumerate(rows, 1):
            cells = "".join(f"<td>{v:.4g}</td>" if v is not None else "<td>—</td>" for v in metrics)
            table_rows.append(
                f"<tr><td>{index:02d}</td><th scope='row'>{escape(name)}</th>"
                f"<td>{format_score(k1)}</td><td>{format_score(k2)}</td>"
                f"{cells}<td>{escape(windows)}</td><td>{escape(status)}</td></tr>"
            )
        panels.append(f"""
        <section><h2>{phase}</h2><p>{len(rows)} 个文件</p>
        {bar_chart(rows, "K1")}
        {bar_chart(rows, "K2")}
        <details><summary>查看每个文件的数值</summary>
          <table><thead><tr><th>序号</th><th>文件</th><th>K1 健康值</th><th>K2 健康值</th><th>K1 与 K2 的 Pearson r</th><th>N_TC/K1 中位数</th><th>N_TC/K2 中位数</th><th>K1/K2 中位数</th><th>工况时间</th><th>说明</th></tr></thead>
          <tbody>{''.join(table_rows)}</tbody></table>
        </details></section>
        """)
    with destination.open("x", encoding="utf-8") as output:
        output.write(f"""<!doctype html>
<html lang="zh-CN"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>阶段健康值</title>
<style>
  :root {{ color-scheme: light dark; }}
  body {{ margin: 0 auto; max-width: 66rem; padding: 1.25rem; font: 1rem system-ui, sans-serif; }}
  h1, h2 {{ margin: 0; }}
  main {{ display: grid; grid-template-columns: repeat(auto-fit,minmax(min(100%,25rem),1fr)); gap: 2rem; }}
  section {{ min-width: 0; }}
  figure {{ margin: 1rem 0; }}
  figcaption {{ font-weight: 600; }}
  .chart-scroll {{ overflow-x: auto; }}
  svg {{ display: block; width: 100%; }}
  text {{ fill: currentColor; font-size: 13px; }}
  .lane {{ fill: GrayText; opacity: .13; }}
  .axes {{ fill: none; stroke: GrayText; stroke-width: 1; }}
  .valid {{ fill: light-dark(#087492,#64c8e7); }}
  .zero {{ stroke: light-dark(#087492,#64c8e7); stroke-width: 2; }}
  .missing {{ stroke: GrayText; stroke-width: 1.5; }}
  table {{ width: 100%; border-collapse: collapse; font-size: .85rem; }}
  th, td {{ text-align: left; padding: .35rem; border-bottom: 1px solid GrayText; overflow-wrap: anywhere; }}
</style></head><body>
<h1>阶段健康值</h1>
<main>{''.join(panels)}</main>
</body></html>""")


def waveform_panel(name, timestamps, signals, spans):
    indices = np.unique(np.r_[np.linspace(0, len(timestamps) - 1, min(1600, len(timestamps)), dtype=int),
                               [i for span in spans for i in (span["start"], span["end"])]].astype(int))
    x = 58 + 900 * timestamps / timestamps[-1]
    labels = list(dict.fromkeys(span["label"] for span in spans))
    bands, rows = [], []
    palette = ("#4287bb", "#d78d25", "#699849", "#9c73b2", "#b96060", "#48988d")
    for span in spans:
        color = palette[labels.index(span["label"]) % len(palette)]
        start = x[span["start"]]
        stop = x[min(span["end"] + 1, len(x) - 1)]
        label = escape(span["label"])
        bands.append(f'<rect x="{start:.2f}" y="0" width="{max(.3, stop-start):.2f}" '
                     f'height="80" fill="{color}" opacity=".20"><title>{label}</title></rect>')
        rows.append(f'<tr><td>{label}</td><td>{escape(span["first"])}</td><td>{escape(span["last"])}</td></tr>')
    charts = []
    for column, channel in enumerate(("K1", "K2", "N_TC", "H_p")):
        values = signals[indices, column]
        valid = np.isfinite(values)
        path, limits = [], ""
        if valid.any():
            low, high = values[valid].min(), values[valid].max()
            normalized = (values - low) / (high - low) if high > low else np.full_like(values, .5)
            previous = False
            for position, value, present in zip(x[indices], normalized, valid):
                if present:
                    path.append(f'{"L" if previous else "M"}{position:.2f} {74-68*value:.2f}')
                previous = present
            limits = f'<text x="0" y="12">{high:.5g}</text><text x="0" y="77">{low:.5g}</text>'
        charts.append(f'<figure><figcaption>{channel}</figcaption><svg viewBox="0 0 975 84" role="img" '
                      f'aria-label="{channel} 波形">{"".join(bands)}{limits}'
                      f'<path d="{" ".join(path)}" fill="none" stroke="currentColor"/></svg></figure>')
    return (f'<details><summary>{escape(name)}</summary>{"".join(charts)}'
            f'<p>记录时间 0–{timestamps[-1]:.2f} 秒</p>'
            f'<table><thead><tr><th>阶段</th><th>开始</th><th>结束</th></tr></thead>'
            f'<tbody>{"".join(rows)}</tbody></table></details>')


def write_waveforms(destination, panels):
    with destination.open("x", encoding="utf-8") as output:
        output.write(f"""<!doctype html><html lang="zh-CN"><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1"><title>信号波形与阶段划分</title>
<style>:root{{color-scheme:light dark}} body{{font:1rem system-ui;margin:2rem auto;max-width:64rem;padding:0 1rem}}
details{{border-bottom:1px solid GrayText;padding:.65rem 0}} figure{{margin:1rem 0}} svg{{width:100%;display:block}}
td,th{{padding:.25rem .7rem;text-align:left}}</style>
<h1>信号波形与阶段划分</h1><p>展开文件查看原始信号波形、阶段底色和起止时间。</p>
{''.join(panels)}</html>""")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--encoding", default="utf-8-sig")
    parser.add_argument("--column-map", type=Path, help="JSON 映射，键是标准列名，值是输入 CSV 列名")
    parser.add_argument("--waveforms", type=Path, help="额外生成波形与阶段划分 HTML")
    args = parser.parse_args()
    try:
        column_map = read_column_map(args.column_map)
    except (OSError, ValueError) as error:
        parser.error(str(error))
    sources = sorted(path for path in args.directory.iterdir()
                     if path.suffix.lower() in CSV_SUFFIXES and path.is_file()) if args.directory.is_dir() else []
    if not sources:
        parser.error("目录中没有 .csv 或 CSV 格式的 .txt 文件")
    batch = {phase: [] for phase in HEALTH_PHASES}
    panels = []
    for source in sources:
        try:
            timestamps, signals, spans = load_classified(source, args.encoding, column_map)
        except (OSError, ValueError) as error:
            for rows in batch.values():
                rows.append((source.name, None, None, (None,) * 4, str(error), ""))
            if args.waveforms is not None:
                panels.append(f"<p>{escape(source.name)} · {escape(str(error))}</p>")
            continue
        if args.waveforms is not None:
            panels.append(waveform_panel(source.name, timestamps, signals, spans))
        for phase in HEALTH_PHASES:
            batch[phase].append((source.name, *score_phase(timestamps, signals, spans, phase)))
    try:
        write_batch_report(args.report, batch)
        if args.waveforms is not None:
            write_waveforms(args.waveforms, panels)
    except OSError as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
