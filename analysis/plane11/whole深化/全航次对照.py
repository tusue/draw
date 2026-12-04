import csv
from pathlib import Path
import numpy as np
out=Path(__file__).resolve().parent
with (out.parent/'10秒窗口特征.csv').open(encoding='utf-8-sig') as f:
    rows=list(csv.DictReader(f))
def col(k): return np.array([float(v[k]) for v in rows])
names=np.array([v['文件'] for v in rows])
t,h,l,r,n=map(col,['相对起始秒','高度中位数','K1中位数','K2中位数','转速中位数'])
delta=lambda x: np.r_[0,np.diff(x)]
eligible=(h>=3000)&(l>=70)&(r>=70)&(delta(t)==10)&np.r_[False,names[1:]==names[:-1]]
x=np.column_stack([h,l,r,delta(h),delta(l),delta(r)])/np.array([300,3,3,100,2,2])
summary=[]
groups={k:np.flatnonzero(eligible&(names==k)) for k in np.unique(names)}
for name,ids in groups.items():
    biases=[]; variability=[]; counts=[]
    sd=col('转速标准差')
    for i in ids:
        best=[]
        for other,idx in groups.items():
            if other==name: continue
            dist=abs(x[idx]-x[i]); ok=(dist<=1).all(1)
            if ok.any(): best.append(idx[ok][np.argmin((dist[ok]**2).sum(1))])
        if len(best)>=5:
            biases.append(n[i]-np.median(n[best]))
            variability.append(sd[i]-np.median(sd[best]))
            counts.append(len(best))
    for minimum in (5,8,10):
        mask=np.array(counts)>=minimum
        v=np.array(biases)[mask]; vol=np.array(variability)[mask]
        summary.append([name,minimum,len(ids),len(v),round(len(v)/len(ids),4),np.median(v) if len(v) else '',np.median(vol) if len(v) else ''])
with (out/'全部航次高空对照.csv').open('w',encoding='utf-8-sig',newline='') as f:
    w=csv.writer(f);w.writerow(['航次','最低参照航次数','候选窗口','匹配窗口','覆盖率','转速偏差中位数','窗内标准差偏差中位数']);w.writerows(summary)
for minimum in (5,8,10):
    subset=sorted([r for r in summary if r[1]==minimum and r[3]],key=lambda r:r[5])
    print(minimum,[(r[0][-4:],r[3],r[5]) for r in subset[:4]],'coverage',sum(r[3] for r in subset),sum(len(v) for v in groups.values()))
assert len(summary)==54
