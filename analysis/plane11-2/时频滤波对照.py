"""在连续的 16 Hz 数据段内对照原始信号和 5 点因果均值滤波。"""
import csv
from pathlib import Path

import numpy as np

from 复现实验 import OUT, trend_groups
from 轮次趋势 import chart

SOURCE = OUT.parents[1] / "data/plane11-2"
DEST = OUT / "时频与滤波"
CHANNELS = ["H_p", "N_TC", "K1", "K2"]
WIDTH = 256
FREQ = np.fft.rfftfreq(WIDTH, 1/16)
HANN = np.hanning(WIDTH)
AXIS = np.arange(WIDTH) - (WIDTH-1)/2


def windows(path):
    a = np.loadtxt(path, delimiter=",", skiprows=1, usecols=(1,2,3,4))
    t = np.loadtxt(path, delimiter=",", skiprows=1, usecols=0, dtype=str)
    dt = np.diff(np.char.add("2000-01-01T", t).astype("datetime64[ms]").astype("int64"))
    valid = np.isfinite(a).all(1) & (a != 0).any(1)
    cuts = np.r_[0, np.flatnonzero(~np.isin(dt,[62,63]) | (valid[1:] != valid[:-1]))+1, len(a)]
    raw, smooth = [], []
    for lo, hi in zip(cuts[:-1],cuts[1:]):
        count = (hi-lo-4)//WIDTH
        if not valid[lo] or count < 1:
            continue
        segment = a[lo:lo+4+count*WIDTH]
        average = np.lib.stride_tricks.sliding_window_view(segment,5,axis=0).mean(-1)
        raw.append(segment[4:].reshape(count,WIDTH,4))
        smooth.append(average.reshape(count,WIDTH,4))
    return np.concatenate(raw), np.concatenate(smooth)


def features(x):
    slope = (x*AXIS[None,:,None]).sum(1)/(AXIS@AXIS)
    y = x-x.mean(1,keepdims=True)-slope[:,None,:]*AXIS[None,:,None]
    p = abs(np.fft.rfft(y*HANN[None,:,None],axis=1))**2/(WIDTH*(HANN@HANN))
    p[:,1:-1] *= 2
    d = np.diff(x,axis=1)*16
    stats = {"峰峰值P95":np.ptp(x,axis=1), "去趋势标准差P95":y.std(1),
             "变化率均方根P95":np.sqrt((d*d).mean(1)), "绝对斜率P95":abs(slope)*16}
    for lo,hi in [(0,0.25),(0.25,1),(1,4),(4,8)]:
        mask = (FREQ>0)&(FREQ>=lo)&((FREQ<hi) if hi<8 else (FREQ<=hi))
        stats[f"{lo}–{hi} Hz 功率P95"] = p[:,mask].sum(1)
    return {k:np.percentile(v,95,axis=0) for k,v in stats.items()}


def save(path,rows):
    with path.open("w",newline="",encoding="utf-8-sig") as f:
        w=csv.DictWriter(f,fieldnames=rows[0])
        w.writeheader()
        w.writerows(rows)


def main():
    DEST.mkdir(exist_ok=True)
    groups = trend_groups(SOURCE)
    rows=[]
    for path in sorted(SOURCE.glob("*.csv"),key=lambda p:int(p.stem[-4:])):
        run=int(path.stem[-4:])
        raw, smooth=windows(path)
        r={"轮次":run,"来源":groups[path.name],"文件":path.name,"卡滞注入":int(run in (16,31)),"有效窗数":len(raw)}
        for label,x in [("原始",raw),("滤波",smooth)]:
            for name,values in features(x).items():
                r.update({f"{c} · {name} · {label}":v for c,v in zip(CHANNELS,values)})
        rows.append(r)
    save(DEST/"逐轮特征.csv",rows)
    html=['<!doctype html><meta charset=utf-8><title>plane11-2 时频与滤波</title><style>body{font:16px system-ui;color:#183638;margin:2rem auto;max-width:1400px;padding:0 1rem}section{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(100%,450px),1fr));gap:1rem}article{padding:1rem;border:1px solid #ccdada}svg{width:100%;font:11px system-ui;fill:#526267}</style><h1>plane11-2 · 时频特征与滤波对照</h1><p>青绿 ● whole　橙色 ● broken　红色虚线标出卡滞注入轮次。每对图分别使用原始信号和过去 5 点（含当前点）的平均值，各图纵轴独立。</p><p>16 Hz 连续有效段内取不重叠的 16 秒窗。跳过四通道同时为零、时间间断和滤波预热，两个分支使用相同窗口。每个文件取窗统计量的第 95 百分位。频带功率由线性去趋势、Hann 窗单边功率谱求和，排除直流，频率分辨率 0.0625 Hz。</p>']
    for c in CHANNELS:
        html.append(f'<h2>{c}</h2><section>')
        for key in rows[0]:
            if key.startswith(c+" · ") and key.endswith("原始"):
                html.extend(chart(rows,k) for k in [key,key[:-2]+"滤波"])
        html.append("</section>")
    (DEST/"趋势图.html").write_text("".join(html),encoding="utf8")
    compare=[]
    for key in rows[0]:
        if not key.startswith("N_TC · "):continue
        ref=[r[key] for r in rows if r["来源"]=="whole" and not r["卡滞注入"]]
        cases=[r[key] for r in rows if r["卡滞注入"]]
        compare.append(dict(特征=key,参照最低=min(ref),参照最高=max(ref),轮16=cases[0],轮31=cases[1],
                            双轮均在同侧范围外=int(max(cases)<min(ref) or min(cases)>max(ref))))
    save(DEST/"转速滤波对照.csv",compare)


if __name__=="__main__":
    main()
