import csv
from pathlib import Path
import numpy as np
out=Path(__file__).resolve().parent
history={k:[] for k in (1,3,5)}; rows=[]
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
            rows.append([p.stem,k,len(y),np.sqrt(np.mean(y*y)),np.sqrt(np.mean(residual**2)),np.mean(abs(y)),np.mean(abs(residual))])
        previous.append((X.T@X/len(y),X.T@y/len(y)))
with (out/'提前预测回放.csv').open('w',encoding='utf-8-sig',newline='') as f:
    w=csv.writer(f);w.writerow(['航次','提前秒数','有效起点','保持当前转速RMSE','模型RMSE','保持当前转速MAE','模型MAE']);w.writerows(rows)
assert len(rows)==51
for k in history:
    v=np.array([r[2:] for r in rows if r[1]==k]);print(k,int(sum(v[:,0])),sum(v[:,2]<v[:,1]),np.median(1-v[:,2]/v[:,1]),np.median(v[:,1:],axis=0))
