"""离线实验。运行 python analysis/plane11/冷却器实验.py 可重建结果。"""
import csv
from collections import defaultdict
from pathlib import Path

import numpy as np

from features import OUT, SOURCE


DEST = OUT / "冷却器实验"


def save(path, rows):
    with path.open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=rows[0])
        w.writeheader()
        for row in rows:
            w.writerow({k: "" if isinstance(v, float) and not np.isfinite(v) else v
                        for k, v in row.items()})


def pct(values, p):
    return np.percentile(values, p) if len(values) else np.nan


def response(seconds, ok, direction):
    h, n, l, r = seconds.T
    delays = []
    i = 5
    while i + 15 <= len(n):
        before, after = slice(i-5, i), slice(i+10, i+15)
        block = slice(i-5, i+15)
        if ok[block].all() and np.ptp(h[block]) <= 200:
            engines = seconds[:, 2:]
            base = np.median(engines[before], axis=0)
            change = direction*(np.median(engines[after],axis=0)-base)
            flat = max(np.ptp(engines[before],axis=0).max(),np.ptp(engines[after],axis=0).max()) <= 2
            n0 = np.median(n[before])
            step = direction*(np.median(n[after])-n0)
            if flat and min(change)>=5 and step>=1000 and max(np.ptp(n[before]),np.ptp(n[after]))<=0.4*step:
                onset = np.flatnonzero(np.all(direction*(engines[i:i+15]-base)>=1,axis=1))
                hit = np.flatnonzero(direction*(n[i:i+15]-n0)>=step/2)
                if len(onset) and len(hit):
                    delays.append(int(hit[0]-onset[0]))
                    i += 20
                    continue
        i += 1
    return delays


def load(path):
    a = np.loadtxt(path, delimiter=",", skiprows=1, usecols=(1,2,3,4))
    t = np.loadtxt(path, delimiter=",", skiprows=1, usecols=0, dtype="U16")
    ms = np.char.add("2000-01-01T", t).astype("datetime64[ms]").astype("int64")
    dt = np.diff(ms)
    if not np.isin(dt,[62,63]).all():
        raise ValueError(f"{path.name} 时间戳间隔异常")
    end = len(a)//160*160
    b = a[:end].reshape(-1,160,4)
    valid = np.isfinite(b).all(axis=2) & (b!=0).any(axis=2)
    ok = valid.all(axis=1)
    h,n,l,r = np.median(b,axis=1).T
    dh = np.median(b[:,-16:,0],axis=1)-np.median(b[:,:16,0],axis=1)
    keys = list(zip(np.floor(h/1000), np.floor(l/5), np.floor(r/5),
                    np.where(dh>50,1,np.where(dh< -50,-1,0))))
    groups = defaultdict(list)
    for k,v,good in zip(keys,n,ok):
        if good:
            groups[k].append(v)
    ref = {k:np.percentile(v,[10,50]) for k,v in groups.items() if len(v)>=3}
    steady = ok & (np.ptp(b[:,:,0],axis=1)<=100) & (np.ptp(b[:,:,2:],axis=1).max(axis=1)<=2)
    time = np.arange(160)-79.5
    ns = b[steady,:,1]
    detrended = ns - ((ns@time)/(time@time))[:,None]*time
    widths = np.diff(np.percentile(detrended,[5,95],axis=1),axis=0).ravel() if len(ns) else []
    sec = np.median(b.reshape(-1,16,4),axis=1)
    up,down = [response(sec,valid.reshape(-1,16).all(axis=1),s) for s in (1,-1)]
    meta = {"原始行数":len(a),"末尾不足10秒点数":len(a)-end,"有效窗":sum(ok),"稳态窗":sum(steady),
            "稳态波动P90":pct(widths,90),"升速事件":len(up),"升速响应中位秒":pct(up,50),
            "降速事件":len(down),"降速响应中位秒":pct(down,50)}
    return int(path.stem[-4:]), keys,n,ok,l-r,ref,meta


def spans(mask):
    change = np.diff(np.r_[False,mask,False].astype(int))
    return zip(np.flatnonzero(change==1),np.flatnonzero(change==-1))


def main(source=SOURCE, destination=DEST, groups=None):
    destination.mkdir(exist_ok=True)
    paths = sorted(source.glob("*.csv"), key=lambda p: int(p.stem[-4:]))
    flights = [load(p) for p in paths]
    sources = {int(p.stem[-4:]): groups[p.name] for p in paths} if groups is not None else {}
    summary, events, details = [], [], []
    for i,(run,keys,n,ok,imb,_,meta) in enumerate(flights):
        for mode, others in [("留一轮",flights[:i]+flights[i+1:]),("仅历史",flights[:i])]:
            groups = defaultdict(list)
            for other in others:
                for k,v in other[5].items():
                    groups[k].append(v)
            limits = {k:np.median(v,axis=0) for k,v in groups.items() if len(v)>=3}
            lo,mid = np.array([limits.get(k,[np.nan,np.nan]) for k in keys]).T
            scored = ok & np.isfinite(mid)
            residual = n-mid
            margin = n-lo
            low = scored & (margin<0)
            periods = list(spans(low))
            for start,end in periods:
                if end-start>=3:
                    events.append(dict(轮次=run,模式=mode,起始秒=start*10,首次可告警秒=(start+3)*10,
                                       结束秒=end*10,持续秒=(end-start)*10,平均残差=residual[start:end].mean()))
            # Predict next-window lower-bound crossing while currently above the bound.
            eligible = scored[:-2]&scored[1:-1]&scored[2:]&~low[1:-1]
            pred = eligible & (2*margin[1:-1]-margin[:-2]<0)
            actual = eligible & low[2:]
            row = dict(轮次=run,模式=mode,**meta,可评分窗=sum(scored),覆盖率=sum(scored)/sum(ok),
                       残差P5=pct(residual[scored],5),残差P50=pct(residual[scored],50),
                       残差P95=pct(residual[scored],95),
                       最长偏低秒=max(((b-a)*10 for a,b in periods),default=0) if any(scored) else np.nan,
                       每评分小时亏损量=np.maximum(-margin[scored],0).mean()*3600 if any(scored) else np.nan,
                       持续30秒事件数=sum(b-a>=3 for a,b in periods) if any(scored) else np.nan,
                       左高窗=sum(scored&(imb>=2)),左高残差中位=pct(residual[scored&(imb>=2)],50),
                       右高窗=sum(scored&(imb<=-2)),右高残差中位=pct(residual[scored&(imb<=-2)],50),
                       可评预测次数=sum(eligible),下窗实际新低=sum(actual),预报次数=sum(pred),命中次数=sum(pred&actual))
            summary.append(row)
            if groups is not None:
                row["来源"] = sources[run]
            for j in np.flatnonzero(scored):
                details.append(dict(轮次=run,模式=mode,窗结束秒=(j+1)*10,匹配轮数=len(groups[keys[j]]),
                                    实测=n[j],参考中位=mid[j],参考下界=lo[j],残差=residual[j]))
    save(destination / "逐轮指标.csv",summary)
    save(destination / "持续偏低事件.csv",events)
    save(destination / "逐窗对照.csv",details)
    from 轮次趋势 import GROUP_COLORS, chart
    html = ['<!doctype html><meta charset="utf-8"><title>冷却器实验</title><style>body{font:16px system-ui;max-width:1280px;margin:32px auto;color:#184442}section{display:grid;grid-template-columns:repeat(auto-fit,minmax(360px,1fr));gap:18px}article{padding:12px;border:1px solid #ddd}svg{width:100%;font-size:11px}</style><h1>冷却器特征随仿真轮次的变化</h1><p>横轴为文件名轮次，纵轴为图题指标。点为有观测的轮次，悬停可查看数值。两种模式的工况参考集不同。</p>']
    html.append(f"<p>数据目录 <b>{source.parent.name}/{source.name}</b> · {len(flights)} 轮仿真</p>")
    if groups is not None:
        html.append("<p>" + "　".join(
            f'<span style="color:{color}">●</span> {group}（{sum(v == group for v in sources.values())} 轮）'
            for group, color in GROUP_COLORS.items()) + "</p>")
    for mode in ["留一轮","仅历史"]:
        html.append(f"<h2>{mode}</h2><section>")
        for key in ["残差P5","残差P50","残差P95","最长偏低秒","每评分小时亏损量","持续30秒事件数","覆盖率","左高残差中位","右高残差中位"] + (["升速响应中位秒","降速响应中位秒","稳态波动P90"] if mode=="留一轮" else []):
            selected=[r for r in summary if r["模式"]==mode and np.isfinite(r[key])]
            if selected:
                html.append(chart(selected,key))
        html.append("</section>")
    (destination/"实验曲线.html").write_text("".join(html),encoding="utf-8")


if __name__=="__main__":
    main()
