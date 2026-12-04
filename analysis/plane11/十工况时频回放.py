"""Offline replay. Run with draw's existing Python environment; reads only plane11/whole."""
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'draw'))

from phase_features import GROUPS, HZ, KEYS, SELECTED_PHASES, extract
from phase_scoring import (META, ablation, calibrated_groups, evidence, historical, references, seconds_union)
from phase_report import write_report
from flight_scores import write_flight_scores

SOURCE = ROOT/'data/plane11/whole'
OUTPUT = ROOT/'analysis/plane11/whole十工况时频预警'


def save(table, folder, name):
    table.to_csv(folder/name, index=False, encoding='utf-8-sig', float_format='%.8g')


def run(folder):
    paths = sorted(SOURCE.glob('synth_plane11_*.csv'))
    files = {int(p.stem[-4:]):p for p in paths}
    if len(files) != len(paths) or len(files)<4:
        raise ValueError('需要至少四个轮次唯一的 whole 文件')
    order = {r:i for i,r in enumerate(files)}
    blocks, segments = [], []
    for path in files.values():
        data, spans = extract(path)
        blocks.append(data)
        segments.extend(spans)
    rows = pd.concat(blocks, ignore_index=True)
    names = [k for k in rows if k not in KEYS]
    print(f'{len(files)} flights, {len(rows)} windows/stages, {len(names)} features', flush=True)
    center,width,counts,past,hist_z = references(rows,names,order)
    z = (rows[names].to_numpy()-center)/width
    groups = calibrated_groups(rows,names,z)
    events = evidence(rows,names,groups,center,width,counts,GROUPS)
    matched, comparison = ablation(rows,names,groups,center,width,counts)
    trend = historical(rows,names,past,hist_z,order)
    write_flight_scores(folder, rows, names, past, hist_z, order, trend)
    flags = trend[trend.提示.ne('')]
    ranked = flags.assign(累计强度=flags[['正累计','负累计']].max(axis=1)).sort_values('累计强度',ascending=False)
    risks = ranked.groupby(['轮次','工况','提示']).agg(
        提示项数=('特征','size'),最强特征=('特征','first'),窗口类型=('类型','first'),累计强度=('累计强度','first'),
        贡献窗起秒=('贡献窗起秒','first'),贡献窗末秒=('贡献窗末秒','first'),
        相关提示项=('特征',lambda s:'；'.join(dict.fromkeys(s)))).reset_index()
    save(risks,folder,'航后风险复核.csv')
    save(trend,folder,'逐航次历史趋势.csv')
    save(flags,folder,'趋势提示.csv')
    save(events,folder,'异常事件.csv')
    save(matched,folder,'同预算对照.csv')
    save(comparison,folder,'同预算事件明细.csv')
    segments = pd.DataFrame(segments,columns=['轮次','工况','片段','秒'])
    summary, coverage, feature_summary = [], [], []
    residual_j = names.index('关系|N_TC~负荷|同负荷转速')
    rows['N_TC同负荷参照'] = center[:,residual_j]
    rows['N_TC同负荷残差'] = rows['关系|N_TC~负荷|同负荷转速']-rows['N_TC同负荷参照']
    rows['同向残差持续秒'] = np.nan
    for _, sample in rows[rows.类型.eq('窗')].groupby(['轮次','片段']):
        s = np.sign(sample.N_TC同负荷残差)
        streak = s.ne(s.shift()).cumsum()
        elapsed = sample.末秒-sample.末秒.groupby(streak).transform('first')
        rows.loc[sample.index,'同向残差持续秒'] = elapsed.where(s.notna() & s.ne(0))
    for group, (strength,best,cut) in groups.items():
        rows[group+'组强度'] = strength
        rows[group+'组最偏特征'] = np.where(np.isfinite(strength), np.asarray(names)[best], '')
        rows[group+'组门槛'] = cut
    save(rows,folder,'窗口与阶段特征.csv.gz')
    workload = events.groupby(['轮次','工况']).size()
    for run_id in files:
        for phase in SELECTED_PHASES:
            subset = rows[(rows.轮次==run_id)&(rows.工况==phase)]
            ids = subset.index.to_numpy()
            seg = segments[(segments.轮次==run_id)&(segments.工况==phase)]
            seconds = seg.秒.sum()
            any_ok = np.isfinite(z[ids]).any(1)
            scored = seconds_union(subset[any_ok])
            selected = subset.类型.eq('窗').to_numpy()
            strengths = np.stack([g[0][ids] for g in groups.values()])
            marked = (strengths>1).any(0)
            can_window = selected & any_ok
            summary.append(dict(轮次=run_id,工况=phase,连续片段=len(seg),有效秒=seconds,可评秒=scored,
                覆盖率=scored/seconds if seconds else np.nan,完整窗=selected.sum(),短段=subset.类型.eq('短段').sum(),
                可评完整窗=can_window.sum(),越界窗占比=(marked&can_window).sum()/can_window.sum() if can_window.any() else np.nan,
                合并事件=workload.get((run_id,phase),0),状态='工况未出现' if not seconds else '可评' if scored else '缺少匹配参照或有效特征'))
            seconds_by_mask = {}
            for j,name in enumerate(names):
                vals = subset[name].dropna()
                valid = np.isfinite(z[ids,j])
                valid_count = valid.sum()
                key = valid.tobytes()
                if key not in seconds_by_mask:
                    seconds_by_mask[key] = seconds_union(subset[valid])
                reason = ('工况未出现' if not seconds else '窗长、信号变化或阶段边界不足' if vals.empty else
                          '同条件参照少于3轮' if not valid_count else '部分可评' if valid_count<len(vals) else '已提取值均可评')
                coverage.append(dict(轮次=run_id,工况=phase,特征=name,提取数=len(vals),可评数=valid_count,
                    最少可用参照轮数=int(counts[ids[valid],j].min()) if valid_count else 0,
                    有效秒=seconds,可评秒=seconds_by_mask[key],
                    状态=reason))
                if not vals.empty:
                    feature_summary.append(dict(轮次=run_id,工况=phase,特征=name,中位数=vals.median(),P95=vals.quantile(.95),
                        峰值=vals.max(),峰值窗末秒=rows.末秒.at[vals.idxmax()],可评数=valid_count,
                        越界占比=(abs(z[ids[valid],j])>groups[name.split('|')[0]][2][ids[valid]]).mean() if valid_count else np.nan))
    summary = pd.DataFrame(summary)
    save(summary,folder,'航次工况覆盖.csv')
    save(pd.DataFrame(coverage),folder,'特征覆盖.csv')
    save(pd.DataFrame(feature_summary),folder,'航次工况特征.csv')
    write_report(folder,files,rows,names,center,width,groups,events,trend,risks,summary,matched)
    print(f'{len(events)} merged events, {len(flags)} historical feature indications',flush=True)


if __name__ == '__main__':
    OUTPUT.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=OUTPUT) as scratch:
        folder = Path(scratch)
        run(folder)
        for item in folder.iterdir():
            item.replace(OUTPUT/item.name)

