"""Standalone, offline report with original samples around each event and matched feature bands."""
import json
from pathlib import Path

import numpy as np
import pandas as pd

from phase_features import BAND_NAMES, HZ, TARGETS, clock


def numbers(values):
    return [round(float(x),5) if np.isfinite(x) else None for x in values]


def write_report(folder, files, rows, names, center, width, groups, events, trend, risks, summary, matched):
    panels = []
    for run, batch in events.groupby('轮次',sort=False):
        frame = pd.read_csv(files[run])
        time, _ = clock(frame)
        for event in batch.to_dict('records'):
            phase = event['工况']
            e = int(event['证据窗末行'])
            feature = event['特征']
            group, target, _ = feature.split('|')
            subset = rows[(rows.轮次==run)&(rows.片段==event['片段'])]
            a = max(int(subset.起行.min()),int(event['证据窗起行'])-HZ*24)
            b = min(int(subset.末行.max()),e+HZ*24)
            cond = subset.末行.between(a,b) & subset[feature].notna()
            view = subset[cond]
            j = names.index(feature)
            idx = view.index
            band = width[idx,j]*groups[group][2][idx]
            prefix = '频谱|'+(target if target in TARGETS else 'N_TC')+'|'
            spec = subset[subset.末行.between(a,b)&subset.类型.eq('窗')]
            raw = frame.iloc[a:b+1]
            panel = dict(meta=event, file=files[run].name, clock=frame['T'].iat[e],
                time=numbers(time[a:b+1]), raw=[numbers(raw[c]) for c in TARGETS],
                x=numbers(view.末秒), value=numbers(view[feature]), low=numbers(center[idx,j]-band),
                high=numbers(center[idx,j]+band), peak=float(time[e]),
                specX=numbers(spec.末秒), power=[numbers(spec[prefix+k+'功率']) for k in BAND_NAMES])
            panels.append(panel)
    trend = trend.copy()
    trend.loc[trend.状态.ne('可评'), ['正累计','负累计']] = np.nan
    main = dict(events=panels,trend=json.loads(trend.to_json(orient='records',force_ascii=False)),
                risks=json.loads(risks.to_json(orient='records',force_ascii=False)),runs=list(files),
                bands=BAND_NAMES, hours=round(summary.可评秒.sum()/3600,2), flights=len(files), features=len(names),
                matched=json.loads(matched.to_json(orient='records',force_ascii=False)))
    template = Path(__file__).with_name('phase_report.html.tmpl').read_text(encoding='utf-8')
    bundle = Path(__file__).resolve().parents[2]/'draw/node_modules/plotly.js/dist/plotly.min.js'
    html = template.replace('/* LOCAL_PLOTLY */',bundle.read_text(encoding='utf-8')).replace(
        '/* REPORT_DATA */',json.dumps(main,ensure_ascii=False,allow_nan=False,separators=(',',':')).replace('</','<\\/'))
    (folder/'十工况时频复核.html').write_text(html,encoding='utf-8')

