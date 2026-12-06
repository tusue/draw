"""Build a standalone HTML report from an experiment output directory."""
import argparse
import csv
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
"""


def read_csv(path):
    with path.open(encoding='utf-8-sig', newline='') as source:
        return list(csv.DictReader(source))


def number(value):
    return f'{float(value):.4f}' if value else '—'


def table(headings, rows):
    head = ''.join(f'<th scope="col">{escape(heading)}</th>' for heading in headings)
    body = ''.join('<tr>' + ''.join(f'<td>{cell}</td>' for cell in row) + '</tr>' for row in rows)
    return f'<div class="scroll"><table><thead><tr>{head}</tr></thead><tbody>{body}</tbody></table></div>'


def build(directory, draw_base):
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
    nav = ['<a href="#overview">文件总分</a>']
    totals, sections = [], []
    for index, row in enumerate(files):
        name = row['file']
        file_id = Path(name).stem.split('_')[-1]
        label = {'abnormal': '异常', 'normal': '正常'}.get(row['label'], '测试')
        nav.append(f'<a href="#file-{index}">{label} {escape(file_id)} · 工况明细</a>')
        total_row = [f'<a href="#file-{index}">{label} {escape(file_id)}</a>']
        for model in MODELS:
            alarm = row[f'{model}_alarm']
            status = {'True': '告警', 'False': '未告警'}.get(alarm, '无结论')
            status_class = 'alert' if alarm == 'True' else 'quiet'
            total_row.append(
                f'<strong>{number(row[f"{model}_score"])}</strong> / {number(row[f"{model}_threshold"])}'
                f' <span class="{status_class}">{status}</span><br>'
                f'{escape(row[f"{model}_top_phase"] or "—")} · {escape(row[f"{model}_coverage"])}'
            )
        totals.append(total_row)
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
        sections.append(
            f'<details id="file-{index}" open><summary>{label} {escape(file_id)} · 八工况明细</summary>'
            f'<p class="file">{escape(name)}</p>'
            f'<p><a class="draw" href="{link}" target="_blank" rel="noopener">在 draw 打开原始波形与工况</a></p>'
            f'{table(headings, detail_rows)}</details>'
        )
    overview = table(('测试文件', *NAMES), totals)
    chart = ''
    if (directory / 'scores-by-file.png').is_file():
        chart = ('<details><summary>展开逐文件分数图</summary>'
                 '<img class="figure" src="scores-by-file.png" alt="以文件为横坐标的总分和八工况异常分"></details>')
    html = f"""<!doctype html>
<html lang="zh-CN"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>N_TC 异常检测报告</title><style>{STYLE}</style></head><body><main>
<header><h1>N_TC 异常检测报告</h1><p>{len(files)} 个测试文件 · 三组模型 · 八类工况</p></header>
<nav aria-label="报告导航">{''.join(nav)}</nav>
<section id="overview"><h2>文件总异常分</h2>
<p class="caption">每格依次显示总分、告警阈值、判定、{top_label}和工况覆盖数。{explanation}</p>
{overview}</section>{chart}{''.join(sections)}
<p class="caption">工况分为该文件工况误差的 P99 除以同工况正常训练基线。文件标签按数据目录记录。</p>
</main></body></html>"""
    path = directory / 'report.html'
    path.write_text(html, encoding='utf-8')
    return path


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('directory', type=Path, nargs='?', default=Path(__file__).parent / 'sample-results')
    parser.add_argument('--draw-url', default='http://127.0.0.1:8765')
    args = parser.parse_args()
    print(build(args.directory, args.draw_url))
