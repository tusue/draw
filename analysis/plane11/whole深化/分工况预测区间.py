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
            quant=[np.percentile(residual,[.5,99.5])]
            for mask in [~rapid,rapid]:
                quant.append(np.percentile(residual[mask],[.5,99.5]) if sum(mask)>=30 else [np.nan,np.nan])
            if calibration:
                hist=np.array(calibration)
                common=np.median(hist[:,0,:],axis=0)
                for code,mask in enumerate([~rapid,rapid],1):
                    available=hist[:,code,:]
                    available=available[np.isfinite(available).all(axis=1)]
                    limits=np.median(available,axis=0) if len(available) else common
                    for method,(lo,hi) in [('统一',common),('分组',limits)]:
                        hit=(residual[mask]<lo)|(residual[mask]>hi)
                        rows.append([p.stem,code,method,sum(mask),sum(hit),hi-lo,lo,hi,len(available)])
                        if p.stem.endswith('0043') and method=='分组':
                            for j in np.flatnonzero(mask&(t+3>=3739)&(t+3<=3746)):
                                detail.append([t[j]+3,code,residual[j],lo,hi])
            calibration.append(quant)
        previous.append((X.T@X/len(y),X.T@y/len(y)))
for fname,header,values in [('分工况预测区间.csv',['航次','工况编号','方法','秒数','越界秒数','区间宽','下界','上界','可用分组历史航次数'],rows),('0043分工况区间.csv',['实测秒','工况编号','误差','下界','上界'],sorted(detail))]:
    with (out/fname).open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.writer(f);w.writerow(header);w.writerows(values)
for c in (1,2):
    for method in ('统一','分组'):
        g=[r for r in rows if r[1]==c and r[2]==method];print(c,sum(r[3] for r in g),sum(r[4] for r in g),round(np.median([r[5] for r in g])))
print([(int(r[0]),r[1],int(r[2]),int(r[3]),int(r[4])) for r in sorted(detail)])
assert len(rows)==64 and len(detail)==8
