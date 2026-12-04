import csv
from pathlib import Path
import numpy as np
out=Path(__file__).resolve().parent
history=[];rows=[];target=[]
models={'固定2秒':[0,3],'分布1至3秒':[0,2,3,4],'分布0至5秒':list(range(7))}
for p in sorted((out.parents[2]/'data/plane11/whole').glob('*.csv')):
    a=np.loadtxt(p,delimiter=',',skiprows=1,usecols=(1,2,3,4))
    b=a[:len(a)//16*16].reshape(-1,16,4)
    h,n,l,r=np.median(b,axis=1).T
    ok=(h>=3000)&(l>=70)&(r>=70)&(b!=0).any(2).all(1)
    t=np.flatnonzero(np.convolve(ok.astype(int),np.ones(14,int),'valid')==14)+13
    dl=l[t-2]-l[t-5];dr=r[t-2]-r[t-5]
    e=(l+r)/2
    X=np.column_stack([np.ones(len(t))]+[e[t-k]-e[t-k-3] for k in range(6)])
    y=n[t]-n[t-3]
    if history:
        for label,c in models.items():
            cov=np.mean([z[:,c].T@z[:,c]/len(v) for z,v in history],axis=0)
            rhs=np.mean([z[:,c].T@v/len(v) for z,v in history],axis=0)
            beta=np.linalg.lstsq(cov,rhs,rcond=None)[0]
            res=y-X[:,c]@beta
            cutoff=np.median([np.percentile(abs(v-z[:,c]@beta),99) for z,v in history])
            rows.append([p.stem,label,len(t),np.sqrt(np.mean(res**2)),np.mean(abs(res)),cutoff])
            if p.stem.endswith(('0037','0043')):
                start=2571 if p.stem.endswith('0037') else 3739
                for i in np.flatnonzero((t>=start)&(t<start+4)):target.append([label,t[i],res[i],cutoff,p.stem])
    history.append((X,y))
for name,head,data in [('分布滞后验证.csv',['航次','模型','有效秒数','RMSE','MAE','历史参考值'],rows),('分布滞后候选复核.csv',['模型','相对秒','残差','历史参考值','航次'],target)]:
    with (out/name).open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.writer(f);w.writerow(head);w.writerows(data)
baseline=np.array([r[3] for r in rows if r[1]=='固定2秒'])
for k in models:
    v=np.array([r[3] for r in rows if r[1]==k]);print(k.encode('unicode_escape'),sum(v<baseline),np.median(1-v/baseline),[(round(r[2]),round(r[3])) for r in target if r[0]==k])

