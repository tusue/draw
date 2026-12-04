import csv
from pathlib import Path
import numpy as np
out=Path(__file__).resolve().parent
history=[]; summaries=[]; detail=[]
for p in sorted((out.parents[2]/'data/plane11/whole').glob('*.csv')):
    a=np.loadtxt(p,delimiter=',',skiprows=1,usecols=(1,2,3,4))
    b=a[:len(a)//16*16].reshape(-1,16,4)
    h,n,l,r=np.median(b,axis=1).T
    ok=(h>=3000)&(l>=70)&(r>=70)&(b!=0).any(2).all(1)
    t=np.flatnonzero(np.convolve(ok.astype(int),np.ones(14,dtype=int),'valid')==14)+13
    e=(l+r)/2
    X=np.column_stack([np.ones(len(t)),e[t-2]-e[t-5]])
    y=n[t]-n[t-3]
    if history:
        beta=np.linalg.solve(np.mean([a.T@a/len(z) for a,z in history],0),np.mean([a.T@z/len(z) for a,z in history],0))
        pred=X@beta;res=y-pred
        cutoff=np.median([np.percentile(abs(z-a@beta),99) for a,z in history])
        summaries.append([p.stem,len(history),len(t),*beta,cutoff,np.mean(abs(res)>cutoff),np.sqrt(np.mean(res**2))])
        if p.stem.endswith('0043'):
            for i in np.flatnonzero((t>=3735)&(t<=3755)):
                detail.append([t[i],y[i],pred[i],res[i],np.mean(abs(res)<=abs(res[i])),cutoff])
    history.append((X,y))
for filename,header,rows in [('滞后历史回放.csv',['航次','训练航次数','有效秒数','截距','系数','历史绝对残差P99的航次中位数','超过比例','RMSE'],summaries),('0043滞后残差.csv',['秒','实际三秒变化','预计变化','残差','本航次绝对残差经验分位','历史参考值'],detail)]:
    with (out/filename).open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.writer(f);w.writerow(header);w.writerows(rows)
print('count',len(detail),len(summaries),'last',summaries[-1])
for v in detail:
    if 3740<=v[0]<=3748:print(v[0],*(round(z,3) for z in v[1:]))
