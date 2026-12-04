import csv
from pathlib import Path
import numpy as np
out=Path(__file__).resolve().parent
runs={}
for p in sorted((out.parents[2]/'data/plane11/whole').glob('*.csv')):
    a=np.loadtxt(p,delimiter=',',skiprows=1,usecols=(1,2,3,4))
    blocks=a[:len(a)//16*16].reshape(-1,16,4)
    h,n,l,r=np.median(blocks,axis=1).T
    ok=(h>=3000)&(l>=70)&(r>=70)&(blocks!=0).any(2).all(1)
    t=np.flatnonzero(np.convolve(ok.astype(int),np.ones(14,dtype=int),'valid')==14)+13
    e=(l+r)/2
    X=np.column_stack([e[t-k]-e[t-k-3] for k in range(11)])
    y=n[t]-n[t-3]
    runs[p.stem]=(X,y)
rows=[]
for target,(test,y) in runs.items():
    # Each training run contributes equally to the squared-error objective.
    loss=[];params=[]
    for k in range(11):
        train=[(x[:,k],z) for name,(x,z) in runs.items() if name!=target]
        mx,my=np.mean([[x.mean(),z.mean()] for x,z in train],axis=0)
        slope=np.mean([np.mean((x-mx)*(z-my)) for x,z in train])/np.mean([np.mean((x-mx)**2) for x,z in train])
        intercept=my-slope*mx
        params.append((slope,intercept))
        loss.append(np.mean([np.mean((z-slope*x-intercept)**2) for x,z in train]))
    best=np.argmin(loss)
    rmse=lambda k: np.sqrt(np.mean((y-test[:,k]*params[k][0]-params[k][1])**2))
    rows.append([target,len(y),best,rmse(0),rmse(best),np.sqrt(np.mean(y*y))])
with (out/'时滞留航次验证.csv').open('w',encoding='utf-8-sig',newline='') as f:
    w=csv.writer(f);w.writerow(['航次','有效秒数','训练选出滞后秒','同步RMSE','滞后RMSE','零变化RMSE']);w.writerows(rows)
v=np.array([r[1:] for r in rows]);print(len(rows),v[:,0].sum(),np.unique(v[:,1],return_counts=True),sum(v[:,3]<v[:,2]),np.median(1-v[:,3]/v[:,2]),sum(v[:,3]<v[:,4]),np.median(v[:,2:],axis=0))
