import csv
from pathlib import Path
import numpy as np
out=Path(__file__).resolve().parent
history={3:[]}; rows=[]; calibration=[]; detail=[]
for p in sorted((out.parents[2]/'data/plane11/whole').glob('*.csv')):
    a=np.loadtxt(p,delimiter=',',skiprows=1,usecols=(1,2,3,4))
    b=a[:len(a)//16*16].reshape(-1,16,4)
    h,n,l,r=np.median(b,axis=1).T
    ok=(h>=3000)&(l>=70)&(r>=70)&np.isfinite(b).all((1,2))&(b!=0).any(2).all(1)
    t=np.flatnonzero(np.convolve(ok.astype(int),np.ones(14,int),'valid')==14)+13
    t=t[t+5<len(n)]
    valid_future=np.array([np.isfinite(b[j+1:j+6]).all() and (b[j+1:j+6]!=0).any(2).all() for j in t])
    t=t[valid_future]
    e=(l+r)/2
    X=np.column_stack([np.ones(len(t))]+[e[t-k]-e[t-k-1] for k in range(6)]+[n[t-k]-n[t-k-1] for k in range(3)])
    for k,previous in history.items():
        y=n[t+k]-n[t]
        if previous:
            beta=np.linalg.lstsq(np.mean([v[0] for v in previous],0),np.mean([v[1] for v in previous],0),rcond=None)[0]
            residual=y-X@beta
            # Absolute three-second engine change at forecast issue time.
            rapid=abs(e[t]-e[t-3])>=3
            cool=abs(n[t]-n[t-3])>=2000
            masks=[~rapid,rapid,(~rapid)&(~cool),(~rapid)&cool,rapid&(~cool),rapid&cool]
            quant=[np.percentile(residual,[.5,99.5])]
            for mask in masks:
                quant.append(np.percentile(residual[mask],[.5,99.5]) if sum(mask)>=30 else [np.nan,np.nan])
            if calibration:
                hist=np.array(calibration)
                common=np.median(hist[:,0,:],axis=0)
                for code,mask in enumerate(masks,1):
                    available=hist[:,code,:]
                    available=available[np.isfinite(available).all(axis=1)]
                    limits=np.median(available,axis=0) if len(available) else common
                    if code<3:continue
                    parent=1 if code<5 else 2
                    parenthist=hist[:,parent,:]; parenthist=parenthist[np.isfinite(parenthist).all(axis=1)]
                    parentlim=np.median(parenthist,axis=0) if len(parenthist) else common
                    if len(available)<3:limits=parentlim
                    for method,(lo,hi) in [('双发分组',parentlim),('联合分组',limits)]:
                        hit=(residual[mask]<lo)|(residual[mask]>hi)
                        miss=np.maximum(lo-residual[mask],0)+np.maximum(residual[mask]-hi,0)
                        rows.append([p.stem,code,method,int(sum(mask)),int(sum(hit)),hi-lo,float(miss.sum()),float((hi-lo)*sum(mask)+200*miss.sum())])
                        if p.stem.endswith('0043') and method=='联合分组':
                            for j in np.flatnonzero(mask&(t+3>=3739)&(t+3<=3746)):
                                detail.append([t[j]+3,code,residual[j],lo,hi])
            calibration.append(quant)
        previous.append((X.T@X/len(y),X.T@y/len(y)))
with (out/'预测区间评分.csv').open('w',encoding='utf-8-sig',newline='') as f:
    w=csv.writer(f);w.writerow(['航次','状态','方法','起点数','越界数','宽度','越界距离和','区间评分和']);w.writerows(rows)
for label in ['双发分组','联合分组','局部细分']:
    g=[v for v in rows if v[2]==('联合分组' if label=='局部细分' and v[1]<5 else '双发分组' if label=='局部细分' else label)]
    total=sum(v[3] for v in g)
    byrun={n:sum(v[-1] for v in g if v[0]==n) for n in set(v[0] for v in g)}
    if label=='双发分组':baseline=byrun
    print(total,round(sum(v[3]*v[5] for v in g)/total),round(sum(v[-1] for v in g)/total),sum(byrun[n]<baseline[n] for n in byrun))
assert len(rows)==128
