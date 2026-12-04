"""Per-flight signed feature scores using the same past-only references as the replay."""
import json
from pathlib import Path

import numpy as np
import pandas as pd

from phase_features import SELECTED_PHASES, TARGETS
from phase_scoring import historical

LEVELS = [f'水平|{c}|中位数' for c in TARGETS]
LOAD = '关系|N_TC~负荷|同负荷转速'
DIFF = '关系|K1−K2|中位差'
PAIRS = ('K1→K2', 'K1→N_TC', 'K2→N_TC')
CORR = [f'关系|{pair}|增量相关' for pair in PAIRS]
LAGS = [f'关系|{pair}|响应时滞秒' for pair in (*PAIRS, '双发均值→N_TC')]
DURATION = '动态|阶段|持续秒'
HALF = '关系|K1→K2|半幅秒差'
POWER = [f'频谱|N_TC|{band}Hz功率' for band in ('0–0.25','0.25–1','1–4','4–8')]
RMS = '水平|N_TC|去趋势RMS'
GROUPS = {
    '重点指标': [LOAD, DIFF, DURATION, HALF, RMS, POWER[0]],
    '三通道水平与双发差值': [*LEVELS, DIFF, LOAD],
    '三条曲线的两两相关': CORR,
    '转速跟随时滞': LAGS,
    '启停耗时与升降速': [DURATION, HALF, *[f'动态|{c}|斜率' for c in TARGETS]],
    '冷却器波动和频谱': [RMS, *POWER],
}
LABELS = {LOAD:'N_TC 同负荷残差', DIFF:'K1−K2 中位差', DURATION:'阶段持续时间', HALF:'双发半幅时间差（K2−K1）'}
for pair, key in zip(PAIRS, CORR):
    LABELS[key] = pair.replace('→', ' 与 ')+' 增量相关'


def write_flight_scores(folder, rows, names, past, history_z, order, trend):
    features = list(dict.fromkeys(n for family in GROUPS.values() for n in family))
    pair_scores = historical(rows,names,past,history_z,order,features=CORR)
    trends = pd.concat([trend[trend.特征.isin(features)], pair_scores],ignore_index=True)
    tables = []
    index = pd.MultiIndex.from_product([SELECTED_PHASES,list(order)], names=['工况','轮次'])
    present = rows.groupby(['工况','轮次']).size().reindex(index,fill_value=0)
    for name in features:
        kind = '整段' if name in (DURATION,HALF) else '窗'
        j = names.index(name)
        subset = rows[rows.类型.eq(kind)]
        valid = subset[np.isfinite(past[subset.index,j])]
        scores = trends[trends.特征.eq(name)&trends.类型.eq(kind)].set_index(['工况','轮次']).reindex(index)
        scores['本轮原值中位数'] = valid.groupby(['工况','轮次'])[name].median()
        low = valid[['工况','轮次']].assign(low=history_z[valid.index,j] < -3)
        scores['低于历史参照三个尺度的窗段占比'] = low.groupby(['工况','轮次']).low.mean()
        available = subset.groupby(['工况','轮次'])[name].count().reindex(index,fill_value=0)
        absent = scores.标准分.isna()
        scores['状态'] = np.select([present.eq(0), available.eq(0), scores.可评窗段数.fillna(0).eq(0), absent],
                                   ['工况未出现','本特征无有效窗段','同条件历史参照不足','此前有效航次偏差不足两轮'], default='可评')
        scores['特征'], scores['类型'] = name, kind
        scores['可评窗段数'] = scores.可评窗段数.fillna(0).astype(int)
        tables.append(scores.reset_index())
    full = pd.concat(tables,ignore_index=True)
    columns = ['工况','轮次','类型','特征','标准分','历史参照残差中位数','本轮原值中位数','可评窗段数','历史有效轮数',
               '低于历史参照三个尺度的窗段占比','状态']
    full[columns].to_csv(folder/'航次分数明细.csv',index=False,encoding='utf-8-sig',float_format='%.9g')
    config = dict(phases=SELECTED_PHASES, runs=list(order), groups=GROUPS, labels=LABELS,
                  rows=json.loads(full[columns].to_json(orient='records',force_ascii=False,double_precision=10)))
    root = Path(__file__).resolve().parents[2]
    plotly = (root/'draw/node_modules/plotly.js/dist/plotly.min.js').read_text(encoding='utf-8')
    template = Path(__file__).with_name('flight_scores.html.tmpl').read_text(encoding='utf-8')
    (folder/'分工况航次分数图.html').write_text(template.replace('/* DATA */',json.dumps(config,ensure_ascii=False,allow_nan=False))
                                               .replace('/* PLOTLY */',plotly),encoding='utf-8')
