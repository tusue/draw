"""从 whole 原始文件生成逐轮特征及可离线浏览的趋势图。"""
import csv
from pathlib import Path

import numpy as np

from features import OUT, SOURCE

GROUP_COLORS = {"whole": "#007978", "broken": "#c04b12"}


def chart(rows, key):
    values = np.array([r[key] for r in rows])
    low, high = values.min(), values.max()
    pad = (high-low)*0.08 or max(abs(low)*0.05, 1)
    low, high = low-pad, high+pad
    runs = [r["轮次"] for r in rows]
    labels, dots, points = [], [], []
    for tick in np.linspace(low, high, 5):
        y = 140-120*(tick-low)/(high-low)
        labels.append(f'<path d="M62 {y}h478" stroke="#e1e6eb"/><text x="57" y="{y+4}" text-anchor="end">{tick:.4g}</text>')
    for run, v in zip(runs, values):
        x = 62+478*(run-min(runs))/max(1,max(runs)-min(runs))
        y = 140-120*(v-low)/(high-low)
        points.append(f'{x},{y}')
        group = rows[len(points)-1].get("来源", "")
        color = GROUP_COLORS.get(group, "#007978")
        if run in (16, 31):
            dots.append(f'<path d="M{x} 16V140" stroke="#ac2945" stroke-dasharray="3 4"/>')
            dots.append(f'<text x="{x}" y="12" text-anchor="middle" fill="#ac2945">{run} 卡滞</text>')
        dots.append(f'<circle cx="{x}" cy="{y}" r="4" fill="{color}"><title>第 {run} 轮 · {group} · {v:.7g}</title></circle>')
        labels.append(f'<text transform="translate({x},150) rotate(65)">{run}</text>')
    return (f'<article><b>{key}</b><svg viewBox="0 0 555 177">' + ''.join(labels)
            + f'<polyline points="{" ".join(points)}" fill="none" stroke="{("#85959b" if "来源" in rows[0] else "#007978")}" stroke-width="1.6"/>'
            + ''.join(dots)+'</svg></article>')


def main(source=SOURCE, destination=OUT / "whole轮次趋势", groups=None):
    destination.mkdir(exist_ok=True)
    rows = []
    columns = ["H_p", "N_TC", "K1", "K2"]
    for path in source.glob("*.csv"):
        with path.open(encoding="utf-8-sig") as stream:
            assert next(csv.reader(stream)) == ["T", *columns], path
            data = np.loadtxt(stream, delimiter=",", usecols=(1,2,3,4))
        with path.open(encoding="utf-8-sig") as stream:
            times = [record["T"] for record in csv.DictReader(stream)]
        milliseconds = np.array(["2000-01-01T" + t for t in times], dtype="datetime64[ms]").astype("int64")
        intervals = np.diff(milliseconds)
        intervals[intervals < -43200000] += 86400000
        assert np.isfinite(data).all(), path
        valid = np.any(data != 0, axis=1)
        row = {"轮次": int(path.stem.split("_")[-1]), "文件":path.name,
               "总点数":len(data), "全零点数":int((~valid).sum())}
        row["卡滞注入"] = int(row["轮次"] in (16, 31))
        row.update({"T · 记录点数": len(times), "T · 首末时间跨度（秒）": intervals.sum()/1000,
                    "T · 中位采样间隔（毫秒）": np.median(intervals),
                    "T · 最大采样间隔（毫秒）": intervals.max(),
                    "T · 重复时间间隔数": int((intervals == 0).sum()),
                    "T · 时间倒退次数": int((intervals < 0).sum())})
        if groups is not None:
            row["来源"] = groups[path.name]
        for name, raw in zip(columns, data.T):
            x = raw[valid]
            features = {"均值": x.mean(), "标准差": x.std(), "最小值":x.min(), "最大值":x.max()}
            for p in [5,25,50,75,95]:
                features[f"P{p}"] = np.percentile(x,p)
            features["四分位距"] = features["P75"]-features["P25"]
            features["均方根"] = np.sqrt(np.mean(x*x))
            features["相邻采样平均绝对变化量"] = np.abs(np.diff(raw))[valid[1:] & valid[:-1]].mean()
            row.update({f"{name} · {k}":v for k,v in features.items()})
        rows.append(row)
    rows.sort(key=lambda r:r["轮次"])
    assert len({r["轮次"] for r in rows}) == len(rows)
    with (destination/"逐轮特征.csv").open("w",encoding="utf-8-sig",newline="") as stream:
        writer = csv.DictWriter(stream,fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    title = f'{source.name} · 仿真轮次趋势'
    html = ['<!doctype html><html lang="zh"><meta charset="utf-8"><title>' + title + '</title><style>body{font:16px system-ui;background:#f4f7f7;color:#183638;max-width:1340px;margin:32px auto;padding:0 20px}section{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(100%,420px),1fr));gap:12px}article{background:white;padding:16px;border:1px solid #dae3e3;border-radius:8px}svg{width:100%;display:block;font:11px system-ui;fill:#526267}a{color:#006e70;margin-right:20px}</style>',
            f'<h1>{title}</h1><p>{len(rows)} 个文件。横轴为文件名末尾轮次，圆点代表仿真文件，悬停可查看数值。连线仅用于追踪已有轮次。</p>',
            '<p>红色虚线标出第 16、31 轮卡滞注入。各图纵轴独立。T 使用全部原始时间戳。四个测量通道统计时排除四列同时为零的记录，保留单列零值。标准差按总体计算，相邻变化量仅使用连续有效记录。</p>',
            ''.join(f'<a href="#{c}">{c}</a>' for c in ["T", *columns])]
    if groups is not None:
        html.append('<p>' + '　'.join(
            f'<span style="color:{color}">●</span> {group}（{sum(r["来源"] == group for r in rows)} 个文件）'
            for group, color in GROUP_COLORS.items()) + '</p>')
    for c in ["T", *columns]:
        html.append(f'<h2 id="{c}">{c}</h2><section>')
        html.extend(chart(rows,k) for k in rows[0] if k.startswith(c+" · "))
        html.append('</section>')
    (destination/"趋势图.html").write_text(''.join(html)+'</html>',encoding="utf-8")


if __name__ == "__main__":
    main()
