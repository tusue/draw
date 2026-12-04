"""Equal-flight references, window events, matched-workload comparisons and historical trends."""
import numpy as np
import pandas as pd

from phase_features import AFTER, GROUPS, HZ, STEP, TRANSITIONS

MIN_REFS = 3
META = ['轮次', '工况', '片段', '类型', '起行', '末行', '起秒', '末秒']
EVENT_COLS = ['轮次','工况','片段','起秒','首次满足秒','末秒','起行','末行','证据窗起行','证据窗末行',
              '特征','实测','中心','下界','上界','参照航次数','方向','强度','证据组']


def scale_floor(name):
    group, target, key = name.split('|')
    if '时滞' in key: return .5
    if key.endswith('秒') or key.endswith('秒差'): return 1.
    if '相关' in key or '相干' in key or '占比' in key or key == '谱熵': return .05
    if key == '主频Hz': return 1/16
    unit = 100. if 'N_TC' in target else .5
    if key.endswith('功率'): return unit**2/100
    if '斜率' in key: return unit/8
    return unit


def reference_context(rows, target):
    # K1 and K2 never choose a load bin from their own level.
    dual = (rows.K1负荷+rows.K2负荷)/2
    load = rows.K2负荷 if target == 'K1' else rows.K1负荷 if target == 'K2' else dual
    timed = rows.工况.isin((*TRANSITIONS, AFTER))
    stage = rows.类型.eq('整段')
    return pd.DataFrame({'工况':rows.工况, '类型':rows.类型, '高度带':rows.高度带,
                         '进度桶':rows.进度.clip(upper=12).where(timed & ~stage, 0),
                         '负荷桶':(load//8).where((~timed | (target == 'N_TC~负荷')) & ~stage, 0)})


def references(rows, names, order):
    """Return full-review centers/scales/counts and past-only signed differences and scores."""
    shape = (len(rows), len(names))
    center, width, past, history_z = [np.full(shape, np.nan, dtype='float32') for _ in range(4)]
    counts = np.zeros(shape, dtype='int16')
    raw = rows[names].to_numpy(dtype=float)
    floors = np.array([scale_floor(s) for s in names])
    runs = rows.轮次.to_numpy()
    targets = [n.split('|')[1] for n in names]
    contexts = ('K1', 'K2', 'N_TC~负荷')
    load = ((rows.K1负荷 + rows.K2负荷)/2).to_numpy()
    for context in (*contexts, '其他'):
        cols = np.array([i for i,t in enumerate(targets) if (t if t in contexts else '其他') == context])
        if not len(cols): continue
        keys = reference_context(rows, context)
        for ids in keys.groupby(list(keys), sort=False).indices.values():
            part = pd.DataFrame(raw[np.ix_(ids, cols)])
            slopes = {}
            # Fit a within-bin slope per flight and compare the target at its actual load.
            if context == 'N_TC~负荷':
                origin = (np.floor(load[ids[0]]/8)+.5)*8
                for r,loc in part.groupby(runs[ids]).indices.items():
                    x = load[ids[loc]]
                    y = part.iloc[loc,0].to_numpy()
                    ok = np.isfinite(y)
                    dx = x[ok]-x[ok].mean() if ok.any() else np.array([])
                    slopes[r] = (dx @ (y[ok]-y[ok].mean()))/(dx@dx+len(dx)) if ok.any() else np.nan
                    part.iloc[loc,0] = y-slopes[r]*(x-origin)
            grouped = part.groupby(runs[ids], sort=False)
            med = grouped.median()
            spread = (grouped.quantile(.75)-grouped.quantile(.25))/1.349
            for run, local in grouped.indices.items():
                ix = np.ix_(ids[local], cols)
                for historic in (False, True):
                    eligible = [r for r in med.index if (order[r] < order[run] if historic else r != run)]
                    if len(eligible) < MIN_REFS: continue
                    vals = med.loc[eligible]
                    cnt = vals.count().to_numpy()
                    mid = vals.median().to_numpy(copy=True)
                    mad = vals.sub(mid).abs().median().to_numpy()*1.4826
                    sigma = np.maximum.reduce([mad, spread.loc[eligible].median().to_numpy(), floors[cols]])
                    mid[cnt < MIN_REFS] = np.nan
                    if context == 'N_TC~负荷' and cnt[0] >= MIN_REFS:
                        slope = np.nanmedian([slopes[r] for r in eligible])
                        mid = mid + slope*(load[ids[local],None]-origin)
                    if historic:
                        past[ix] = raw[ix]-mid
                        history_z[ix] = past[ix]/sigma
                    else:
                        center[ix], width[ix], counts[ix] = mid, sigma, cnt
    return center, width, counts, past, history_z


def calibrated_groups(rows, names, z):
    groups = {}
    for group in GROUPS:
        cols = np.array([i for i,n in enumerate(names) if n.startswith(group+'|')])
        values = abs(z[:, cols])
        best = cols[np.where(np.isfinite(values), values, -1).argmax(1)]
        score = abs(z[np.arange(len(rows)), best])
        work = rows[['轮次','工况','类型']].assign(score=score)
        # Each flight casts one vote in its phase/type threshold.
        by_run = work.groupby(['工况','类型','轮次']).score.quantile(.98)
        threshold = by_run.groupby(level=[0,1]).median().clip(lower=3.)
        cut = work.join(threshold.rename('cut'), on=['工况','类型']).cut.to_numpy()
        groups[group] = (score/cut, best, cut)
    return groups


def evidence(rows, names, groups, center, width, counts, active, allowed=None):
    """Two adjacent windows of the same family, or a completed stage, then merge overlapping evidence."""
    hits = []
    raw = rows[names].to_numpy()
    for group in active:
        strengths, best, cuts = groups[group]
        good = strengths > 1
        if allowed is not None: good &= allowed
        stage = rows.类型.eq('整段').to_numpy()
        same = (rows.片段.eq(rows.片段.shift()) & rows.轮次.eq(rows.轮次.shift()) &
                rows.起行.diff().eq(STEP) & rows.类型.eq('窗') & rows.类型.shift().eq('窗')).to_numpy()
        for i in np.flatnonzero(good & (stage | (same & np.r_[False, good[:-1]]))):
            start = i if stage[i] else i-1
            j = best[i]
            row = rows.iloc[i]
            band = cuts[i]*width[i,j]
            hits.append(dict(zip(EVENT_COLS, [int(row.轮次), row.工况, int(row.片段), rows.起秒.iat[start],
                row.末秒, row.末秒, int(rows.起行.iat[start]), int(row.末行), int(row.起行), int(row.末行),
                names[j], raw[i,j], center[i,j], center[i,j]-band, center[i,j]+band, counts[i,j],
                '高' if raw[i,j]>center[i,j] else '低', strengths[i], group])))
    merged = []
    for hit in sorted(hits, key=lambda h:(h['轮次'],h['片段'],h['起行'],h['首次满足秒'])):
        old = merged[-1] if merged else None
        if old and (old['轮次'],old['片段']) == (hit['轮次'],hit['片段']) and hit['起行'] <= old['末行']:
            old['首次满足秒'] = min(old['首次满足秒'], hit['首次满足秒'])
            old['末行'] = max(old['末行'], hit['末行'])
            old['末秒'] = max(old['末秒'], hit['末秒'])
            old['证据组'] = '、'.join(dict.fromkeys([*old['证据组'].split('、'),hit['证据组']]))
            if hit['强度'] > old['强度']:
                for k in EVENT_COLS[8:-1]: old[k] = hit[k]
        else:
            merged.append(hit.copy())
    return pd.DataFrame(merged, columns=EVENT_COLS)


def seconds_union(rows):
    if rows.empty: return 0.
    spans = rows.sort_values(['轮次','片段','起行','末行'])
    total, last, end = 0, None, -1
    for r,s,a,b in spans[['轮次','片段','起行','末行']].itertuples(index=False,name=None):
        if last != (r,s): end = -1
        total += max(0,b-max(a-1,end))
        last, end = (r,s), max(b,end)
    return total/HZ


def ablation(rows, names, groups, center, width, counts):
    common = rows.类型.eq('窗').to_numpy(copy=True)
    for g in ('水平','频谱','关系'): common &= np.isfinite(groups[g][0])
    hours = seconds_union(rows[common])/3600
    variants = {}
    stats = []
    for title, choices in [('水平与动态', GROUPS[:2]), ('加频谱', GROUPS[:3]), ('加参数关系', GROUPS)]:
        events = evidence(rows,names,groups,center,width,counts,choices,common)
        variants[title] = events.sort_values('强度',ascending=False,kind='stable')
    budget = min(int(np.ceil(hours)), *(len(e) for e in variants.values()))
    previous = None
    details = []
    for method, ev in variants.items():
        top = ev.head(budget).copy()
        match = []
        for h in top.to_dict('records'):
            same = previous is not None and ((previous.轮次 == h['轮次']) & (previous.片段 == h['片段']) &
                   (previous.起行 <= h['末行']) & (previous.末行 >= h['起行'])).any()
            match.append('与上版重叠' if same else '新增' if previous is not None else '基础')
        top['对照'] = match
        top['版本'] = method
        details.append(top)
        stats.append(dict(版本=method,共同可评小时=hours,候选事件=len(ev),候选每小时=len(ev)/hours if hours else np.nan,
                          同预算复核数=budget,重叠=match.count('与上版重叠'),新增=match.count('新增')))
        previous = top
    return pd.DataFrame(stats), pd.concat(details,ignore_index=True)


def historical(rows, names, past, history_z, order, features=None):
    if features is None:
        features = [n for n in names if n.split('|')[-1] in
            ('中位数','去趋势RMS','斜率','中位差','同负荷转速','响应时滞秒','持续秒','半幅秒差')
            or n.endswith('Hz功率')]
    records = []
    for (phase,kind), sub in rows.groupby(['工况','类型']):
        flights = {r:g.index.to_numpy() for r,g in sub.groupby('轮次')}
        for name in features:
            j = names.index(name)
            if not np.isfinite(past[sub.index,j]).any(): continue
            history = []
            pos = neg = 0.
            for run in order:
                ids = flights.get(run, np.array([],int))
                ids = ids[np.isfinite(past[ids,j])]
                value = np.median(past[ids,j]) if len(ids) else np.nan
                z = np.nan
                direction = ''
                if np.isfinite(value) and len(history)>=2:
                    med = np.median(history)
                    scale = max(scale_floor(name),1.4826*np.median(abs(np.array(history)-med)))
                    z = (value-med)/scale
                    pos, neg = max(0.,pos+z-.5), max(0.,neg-z-.5)
                    direction = '向上' if pos>=5 else '向下' if neg>=5 else ''
                else: pos = neg = 0.
                contributor = int(ids[np.argmax(abs(history_z[ids,j]))]) if len(ids) else None
                records.append(dict(轮次=run,工况=phase,类型=kind,特征=name,可评窗段数=len(ids),历史有效轮数=len(history),
                    历史三倍尺度越界占比=(abs(history_z[ids,j])>3).mean() if len(ids) else np.nan,
                    历史参照残差中位数=value,标准分=z,正累计=pos,负累计=neg,提示=direction,
                    贡献窗起秒=rows.起秒.iat[contributor] if contributor is not None else np.nan,
                    贡献窗末秒=rows.末秒.iat[contributor] if contributor is not None else np.nan,
                    状态='可评' if np.isfinite(z) else '历史或观测不足'))
                if direction: pos=neg=0.
                if np.isfinite(value): history.append(value)
    return pd.DataFrame(records)

