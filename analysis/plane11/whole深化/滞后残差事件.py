import csv
from pathlib import Path
import numpy as np
out=Path(__file__).resolve().parent
history=[]; episodes=[]; exposures=[]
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
        exposures.append([p.stem,len(t)])
        for sign in [-1,1]:
            idx=np.flatnonzero(sign*res>cutoff)
            for seg in np.split(idx,np.flatnonzero(np.diff(t[idx])!=1)+1):
                if len(seg):
                    peak=seg[np.argmax(sign*res[seg])]
                    episodes.append([p.stem,sign,t[seg[0]],t[seg[-1]],len(seg),t[peak],res[peak],cutoff])
    history.append((X,y))
with (out/'滞后残差连续事件.csv').open('w',encoding='utf-8-sig',newline='') as f:
    w=csv.writer(f);w.writerow(['航次','方向','起始秒','末秒','持续秒数','峰值秒','峰值残差','历史参考值']);w.writerows(episodes)
hours=sum(v[1] for v in exposures)/3600
for length in [1,2,3,4,5]:
    g=[r for r in episodes if r[4]>=length]
    print(length,len(g),sum(r[1]<0 for r in g),round(len(g)/hours,2))
print('hours',hours,'target',[r for r in episodes if r[0].endswith('0043') and r[2]<=3740<=r[3]])
