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
            if calibration:
                lo,hi=np.median(calibration,axis=0)
                rows.append([p.stem,len(calibration),len(y),lo,hi,np.mean(residual<lo),np.mean(residual>hi)])
                if p.stem.endswith('0043'):
                    for j in np.flatnonzero((t+3>=3735)&(t+3<=3750)):
                        detail.append([t[j],t[j]+3,n[t[j]]+(X[j]@beta),n[t[j]+3],residual[j],lo,hi])
            calibration.append(np.percentile(residual,[.5,99.5]))
        previous.append((X.T@X/len(y),X.T@y/len(y)))
for fname,header,values in [('三秒预测历史区间.csv',['航次','校准航次数','起点数','下界误差','上界误差','低于下界比例','高于上界比例'],rows),('0043三秒事前预测.csv',['预测发出秒','实测秒','预测转速','实测转速','误差','参考下界误差','参考上界误差'],detail)]:
    with (out/fname).open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.writer(f);w.writerow(header);w.writerows(values)
v=np.array([r[2:] for r in rows]);print(len(rows),int(sum(v[:,0])),1-np.average(v[:,3]+v[:,4],weights=v[:,0]),1-max(v[:,3]+v[:,4]),1-min(v[:,3]+v[:,4]))
print([(r[1],round(r[4])) for r in detail]);print(detail[0][-2:])
assert len(rows)==16 and len(detail)==16
