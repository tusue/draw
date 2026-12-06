"""Build a standalone HTML report from an experiment output directory."""
import argparse
import csv
from hashlib import sha256
from html import escape
import json
from pathlib import Path
from urllib.parse import urlencode

ROOT = Path(__file__).resolve().parents[1]
MODELS = ('TCN', 'TCN+Transformer', 'TCN+Transformer+CL')
NAMES = ('纯 TCN', 'TCN＋Transformer', 'TCN＋Transformer＋对比学习')
STYLE = """
* {box-sizing:border-box}
body {margin:0;background:#f1f5f7;color:#172d40;font:15px/1.6 'Microsoft YaHei',sans-serif}
main {max-width:1250px;margin:auto;padding:32px 22px 54px}
header {background:#15354c;color:#fff;padding:30px;border-radius:16px}
h1 {margin:0;font-size:clamp(24px,4vw,36px)} h2 {margin:0 0 12px;font-size:22px}
p {margin:8px 0} nav {display:flex;gap:10px;flex-wrap:wrap;margin:18px 0}
a {color:#156680;text-underline-offset:3px} nav a,.draw {padding:6px 12px;border:1px solid #a9c2ce;border-radius:8px}
section,details {background:#fff;border:1px solid #d9e3e8;border-radius:12px;padding:18px;margin:16px 0}
.scroll {overflow:auto} table {width:100%;border-collapse:collapse;font-variant-numeric:tabular-nums}
th,td {padding:9px 12px;text-align:left;border-bottom:1px solid #e1e9ed}
thead {background:#eaf2f6} tbody tr:hover {background:#f5f9fb}
summary {cursor:pointer;font-size:17px;font-weight:700} summary:focus-visible,a:focus-visible {outline:2px solid #156680}
.alert {color:#a13d23;font-weight:bold} .quiet {color:#425d6c}
.file {overflow-wrap:anywhere}.figure {max-width:100%;height:auto} .caption {color:#425d6c}
#file-chart {display:block;width:100%;min-width:1050px;font:12px "Microsoft YaHei",sans-serif}
#file-chart a:hover rect,#file-chart a:focus rect {stroke:#142e40;stroke-width:2}
#file-chart text {fill:#243e4c}
section[id^="event-"]:target {outline:2px solid #c37742}
.legend {display:flex;gap:18px;flex-wrap:wrap}
.swatch {display:inline-block;width:.85em;height:.85em;margin-right:.35em}
"""


def read_csv(path):
    with path.open(encoding='utf-8-sig', newline='') as source:
        return list(csv.DictReader(source))


def number(value):
    return f'{float(value):.4f}' if value else '—'


def table(headings, rows, row_classes=()):
    head = ''.join(f'<th scope="col">{escape(heading)}</th>' for heading in headings)
    body = ''.join(
        f'<tr class="{row_classes[i] if row_classes else ""}">'
        + ''.join(f'<td>{cell}</td>' for cell in row) + '</tr>'
        for i, row in enumerate(rows)
    )
    return f'<div class="scroll"><table><thead><tr>{head}</tr></thead><tbody>{body}</tbody></table></div>'


def locate_alarm(frame, model, phase, baseline, checkpoint, channels, directory, anchor):
    import numpy as np
    from matplotlib import pyplot as plt

    part = frame.loc[frame.phase.eq(phase)].reset_index(drop=True)
    if part.empty or not baseline or not part[model].notna().any():
        return ''
    peak = part[model].idxmax()
    above = part[model].gt(baseline)
    if not above.iloc[peak]:
        return ''
    groups = (part.row.diff().ne(1) | above.ne(above.shift())).cumsum()
    event = part.loc[groups.eq(groups.iloc[peak])]
    first, last, point = event.iloc[0], event.iloc[-1], part.iloc[peak]
    keys = [(task, ch) for task in ('joint', 'cross') for ch in channels]
    target = ''
    if checkpoint:
        scales = np.array(checkpoint['channel_scales'][phase]) * np.tile(checkpoint['scale'], 2)
        residuals = np.array([point[ch] - point[f'{model}_{task}_{ch}_expected'] for task, ch in keys])
        winner = np.argmax(np.abs(residuals) / scales)
        task, ch = keys[winner]
        kind = '跨通道估计' if task == 'cross' else '联合预测'
        target = (f'峰值贡献通道 <b>{ch}</b>（{kind}），实测 {point[ch]:,.2f}，'
                  f'预期 {point[f"{model}_{task}_{ch}_expected"]:,.2f}。')
    start, end = first.elapsed_seconds, last.elapsed_seconds
    margin = max(15, (end-start)*.15)
    local = part.loc[part.elapsed_seconds.between(start-margin,end+margin)]
    fig, axes = plt.subplots(4, 1, sharex=True, figsize=(12,7), layout='constrained')
    for j, (_, block) in enumerate(local.groupby(local.row.diff().ne(1).cumsum())):
        x = block.elapsed_seconds
        axes[0].plot(x, block[model], color='#a13d23', lw=1)
        for ax,ch in zip(axes[1:],channels):
            for col,color,label in [(ch,'#172d40','Observed'),(f'{model}_cross_{ch}_expected','#208496','Cross-channel'),(f'{model}_joint_{ch}_expected','#be8838','Joint forecast')]:
                ax.plot(x, block[col], color=color, lw=1, label=label if j==0 else None)
            ax.set_ylabel(ch)
    axes[0].axhline(baseline,ls='--',color='#777')
    axes[0].set_ylabel('Point score')
    axes[1].legend(ncols=3)
    for ax in axes:
        ax.axvspan(start,end,color='orange',alpha=.15)
        ax.axvline(point.elapsed_seconds,color='#b34b2e',lw=.8)
    axes[-1].set_xlabel('Elapsed time (s)')
    fig.savefig(directory / f'{anchor}.png',dpi=120)
    plt.close(fig)
    return (f'<section id="{anchor}"><h2>{escape(model)} · {escape(phase)}</h2>'
            f'<p><b>{first.time} – {last.time}</b>，记录起点后 {start:.2f}–{end:.2f} 秒。'
            f'峰值出现在 {point.time}，逐点分 {point[model]:.2f}。{target}</p>'
            f'<p>在对文件总分贡献最大的工况内，定位包含最高分点、连续超过正常工况参考值'
            f'（{baseline:.2f}）的采样段。阴影标示该段，竖线标示峰值。</p>'
            f'<img class="figure" src="{anchor}.png" alt="异常时间段和三路实测与预期波形"></section>')


def plot_channel_estimates(directory, models, channels, files, summaries, checkpoints):
    import pandas as pd
    from matplotlib import pyplot as plt

    # Each inference file occupies consecutive rows in the exported CSV.
    columns = ['file', 'row', 'time', 'phase', 'elapsed_seconds', *channels, *models]
    columns += [f'{model}_{task}_{ch}_expected' for model in models for ch in channels for task in ('joint','cross')]
    reader = pd.read_csv(directory / 'point_errors.csv', usecols=columns, chunksize=100_000)
    charts, events = {}, {}
    lookup = {row["file"]: (i,row) for i,row in enumerate(files)}
    def render(name, pieces):
        frame = pd.concat(pieces, ignore_index=True)
        index, row = lookup[name]
        for model in models:
            if row[f'{model}_alarm'] == 'True':
                phase = row[f'{model}_top_phase']
                anchor = f'event-{index}-{MODELS.index(model)}'
                events[name,model] = locate_alarm(frame,model,phase,summaries[model]['baseline'].get(phase),
                                                  checkpoints.get(model),channels,directory,anchor)
        fig, axes = plt.subplots(len(channels), 1, sharex=True, figsize=(14, 8))
        for ax, ch in zip(axes, channels):
            for j, (_, part) in enumerate(frame.groupby(frame['row'].diff().ne(1).cumsum())):
                x = part['elapsed_seconds']
                for k, model in enumerate(models):
                    ax.plot(x, part[f'{model}_cross_{ch}_expected'], color=f'C{k}',
                            lw=1, alpha=.8, label=model if j == 0 else None)
                ax.plot(x, part[ch], color='#242424', lw=.7, label='Observed' if j == 0 else None)
            ax.set_ylabel(ch)
            ax.grid(alpha=.2)
        axes[0].legend(ncols=3)
        axes[-1].set_xlabel('Elapsed time (s)')
        fig.suptitle(name)
        fig.tight_layout()
        filename = f'channel-estimates-{len(charts)+1}.png'
        fig.savefig(directory / filename, dpi=125)
        plt.close(fig)
        charts[name] = filename

    previous, pieces = None, []
    for chunk in reader:
        for name, part in chunk.groupby('file', sort=False):
            if pieces and name != previous:
                render(previous, pieces)
                pieces = []
            pieces.append(part)
            previous = name
    if pieces:
        render(previous, pieces)
    return charts, events


def file_score_chart(files, models, events, maximum):
    from math import ceil
    colors = ['#28788b', '#ad572d', '#715596']
    top, height, left, group = 24, 204, 56, 64
    bottom = top + height
    right = left + group * len(files)
    limit = max(1, ceil(maximum))
    legend = []
    parts = [f'<svg id="file-chart" viewBox="0 0 {right+85} {bottom+282}" '
             'aria-label="按文件名分组的模型异常分柱状图">']
    for i in range(6):
        y = bottom - height*i/5
        parts.append(f'<path d="M{left} {y} H{right}" stroke="#dce4e8"/>'
                     f'<text x="{left-6}" y="{y+4}" text-anchor="end">{limit*i/5:g}</text>')
    parts.append(f'<path d="M{left} {top} V{bottom} H{right}" fill="none" stroke="#526976"/>')
    parts.append(f'<text transform="translate(15 {top+height/2}) rotate(-90)" text-anchor="middle" font-weight="bold">异常分数</text>')
    parts.append(f'<text x="{(left+right)/2}" y="{bottom+270}" text-anchor="middle" font-weight="bold">文件名</text>')
    for i, row in enumerate(files):
        x = left + group*(i+.5)
        name = escape(row['file'])
        for j, model in enumerate(models):
            score = row[f'{model}_score']
            if not score:
                continue
            h = float(score)/limit*height
            width = 42/len(models)
            bx = x-21+j*width
            target = f'event-{i}-{MODELS.index(model)}' if events.get((row['file'],model)) else f'file-{i}'
            status = {'True':'告警','False':'未告警'}.get(row[f'{model}_alarm'], '无结论')
            title = f'{name} · {escape(model)} · {number(score)} · {status}'
            parts.append(f'<a href="#{target}" aria-label="{title}"><title>{title}</title>'
                         f'<rect x="{bx}" y="{bottom-h}" width="{width-2}" height="{max(.5,h)}" fill="{colors[j]}"/></a>')
            if status == '告警':
                parts.append(f'<text pointer-events="none" x="{bx+width/2}" y="{bottom-h-5}" text-anchor="middle" fill="#a33">!</text>')
        parts.append(f'<a href="#file-{i}"><text transform="translate({x-3} {bottom+7}) rotate(72)" '
                     f'text-anchor="start">{name}</text></a>')
    for j,model in enumerate(models):
        threshold = files[0][f'{model}_threshold']
        if threshold:
            y = bottom-height*float(threshold)/limit
            parts.append(f'<path d="M{left} {y} H{right}" stroke="{colors[j]}" stroke-dasharray="6 4" pointer-events="none"/>')
        legend.append(f'<span><i class="swatch" style="background:{colors[j]}"></i>{escape(model)} · 阈值 {number(threshold)}</span>')
    return '<div class="legend">' + ''.join(legend) + '</div><div class="scroll">' + ''.join(parts) + '</svg></div>'


def build(directory, draw_base, training_data=None):
    files = read_csv(directory / 'file_scores.csv')
    scores = read_csv(directory / 'phase_scores.csv')
    spans = json.loads((directory / 'phases.json').read_text(encoding='utf-8'))
    split = json.loads((directory / 'split.json').read_text(encoding='utf-8'))
    weighted = split.get('aggregation') == 'weighted_mean'
    explanation = ('总分按可评分工况的权重求加权平均。顺序启动和起飞前热身的权重为 2，其余为 1。'
                   if weighted else '总分取可评分工况中的最高值。')
    source_label = '最大加权贡献' if weighted else '总分来源'
    top_label = '最大加权贡献工况' if weighted else '最高分工况'
    model_names = dict(zip(MODELS, NAMES))
    models = [model for model in MODELS if files and f'{model}_score' in files[0]]
    maximum = max([1.0] + [float(row[f'{model}_{field}']) for row in files for model in models
                           for field in ('score', 'threshold') if row[f'{model}_{field}']]) * 1.05
    channels = split.get('channels', [])
    charts, events = {}, {}
    if len(channels) == 3 and (directory / 'point_errors.csv').is_file():
        summaries = json.loads((directory / 'summary.json').read_text(encoding='utf8'))
        checkpoints = {}
        for model in models:
            path = directory.parent / f'model-{MODELS.index(model)+1}.pt'
            if not path.exists():
                path = directory.parent / 'models' / path.name
            if path.exists():
                import torch
                state = torch.load(path, map_location='cpu', weights_only=True)
                if (state.get('model') == model and state.get('channels') == channels
                        and state.get('baseline') == summaries[model]['baseline']):
                    checkpoints[model] = state
        charts, events = plot_channel_estimates(directory,models,channels,files,summaries,checkpoints)
    labels = {}
    if training_data:
        for row in files:
            name = row['file']
            test_path = training_data / row['label'] / name
            if row['label'] != 'test' or not test_path.is_file():
                continue
            digest = sha256(test_path.read_bytes()).digest()
            matches = [label for label in ('normal', 'abnormal')
                       if (candidate := training_data / label / name).is_file()
                       and sha256(candidate.read_bytes()).digest() == digest]
            if len(matches) == 1:
                labels[name] = matches[0]
    sample_note = (f'<p>{len(labels)} / {len(files)} 个文件与训练文件 SHA-256 一致。'
                   '这些文件的结果属于样本内推理。</p>' if labels else '')
    nav = ['<a href="#overview">文件总分</a>']
    sections = []
    for index, row in enumerate(files):
        name = row['file']
        file_id = Path(name).stem.split('_')[-1]
        row_label = labels.get(name, row['label'])
        label = {'abnormal': '异常', 'normal': '正常'}.get(row_label, '测试')
        data_directory = ROOT / 'data' / row['label']
        query = urlencode(dict(data_dir=str(data_directory), file=name, layer='ten'))
        link = escape(f'{draw_base.rstrip("/")}/?{query}', quote=True)
        selected = [entry for entry in scores if entry['file'] == name]
        detail_rows = []
        for phase in dict.fromkeys(entry['phase'] for entry in selected):
            intervals = [f'{escape(span["first"])}–{escape(span["last"])}'
                         for span in spans[name] if span['label'] == phase]
            for entry in (item for item in selected if item['phase'] == phase):
                model = entry['model']
                top = row[f'{model}_top_phase'] == phase
                value = number(entry['score'])
                detail_rows.append([escape(phase), escape(model_names[model]),
                                    f'<strong>{value} · {source_label}</strong>' if top else value,
                                    number(entry['p99']), number(entry['baseline']),
                                    escape(entry['count']), escape(entry.get('weight', '—')), escape(entry['status']),
                                    '<br>'.join(intervals) or '—'])
        headings = ('工况', '模型', '异常分', '误差 P99', '训练基线', '有效点', '权重', '状态', '工况时间段')
        chart_link = (f'<p>三路实测值与跨通道预期值（黑线为实测）</p>'
                      f'<img class="figure" loading="lazy" src="{charts[name]}" alt="三路实测与跨通道预期值">'
                      if name in charts else '')
        sections.append(
            f'<details id="file-{index}"><summary>{label} {escape(file_id)} · 八工况明细</summary>'
            f'<p class="file">{escape(name)}</p>'
            f'<p><a class="draw" href="{link}" target="_blank" rel="noopener">在 draw 打开原始波形与工况</a></p>'
            f'{"".join(events.get((name,m), "") for m in models)}{chart_link}{table(headings, detail_rows)}</details>'
        )
    overview = file_score_chart(files, models, events, maximum)
    results = []
    for model in models:
        normal = [row for row in files if labels.get(row['file'], row['label']) == 'normal']
        abnormal = [row for row in files if labels.get(row['file'], row['label']) == 'abnormal']
        alarm_key = f'{model}_alarm'
        if normal and abnormal:
            results.append(f'<li>{escape(model_names[model])} · 异常告警 '
                           f'{sum(row[alarm_key] == "True" for row in abnormal)} / {len(abnormal)} · 正常误报 '
                           f'{sum(row[alarm_key] == "True" for row in normal)} / {len(normal)}</li>')
    result_list = f'<ul>{"".join(results)}</ul>' if results else ''
    chart = ''
    if (directory / 'scores-by-file.png').is_file():
        chart = ('<details><summary>展开逐文件分数图</summary>'
                 '<img class="figure" src="scores-by-file.png" alt="以文件为横坐标的总分和八工况异常分"></details>')
    title = "N_TC、K1、K2 三通道异常检测" if len(channels) == 3 else "N_TC 异常检测报告"
    html = f"""<!doctype html>
<html lang="zh-CN"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>{title}</title><style>{STYLE}</style></head><body><main>
<header><h1>{title}</h1><p>{len(files)} 个推理文件 · {len(models)} 组模型 · 八类工况</p>{sample_note}</header>
<nav aria-label="报告导航">{''.join(nav)}</nav>
<section id="overview"><h2>文件总异常分</h2>
{result_list}
<p class="caption">横轴为完整文件名，纵轴为文件总异常分。每组柱子对应同一文件，同色虚线为模型阈值，叹号标示告警。{explanation}</p>
<p class="caption">点击告警柱定位到对应模型的异常时间段。点击横轴文件名查看全程波形和工况明细。</p>
{overview}</section>{chart}{''.join(sections)}
<p class="caption">工况分为该文件工况误差的 P99 除以同工况正常训练基线。正常和异常标签来自数据目录或哈希匹配的训练文件。</p>
</main><script>
function openFile() {{
  const id = location.hash.slice(1);
  const details = document.getElementById(id);
  if (details) {{
    const panel = details.closest('details');
    if (panel) panel.open = true;
    details.scrollIntoView();
  }}
}}
addEventListener('hashchange', openFile);
document.addEventListener('click', event => {{
  const link = event.target.closest('a[href^="#"]');
  if (link) {{
    const hash = link.getAttribute('href');
    const panel = document.getElementById(hash.slice(1))?.closest('details');
    if (panel) panel.open = true;
    if (hash === location.hash) openFile();
  }}
}});
openFile();
</script></body></html>"""
    path = directory / 'report.html'
    path.write_text(html, encoding='utf-8')
    return path


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('directory', type=Path, nargs='?', default=Path(__file__).parent / 'sample-results')
    parser.add_argument('--draw-url', default='http://127.0.0.1:8765')
    parser.add_argument('--training-data', type=Path, help='Match test recordings against normal and abnormal training files')
    args = parser.parse_args()
    print(build(args.directory, args.draw_url, args.training_data))
