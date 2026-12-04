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
target=names[np.char.endswith(names,'0029')][0]
peers=[np.flatnonzero(eligible&(names==k)) for k in np.unique(names) if k!=target]
result=[]
for i in np.flatnonzero(eligible&(names==target)):
    votes=[]
    for ids in peers:
        dist=abs(x[ids]-x[i]); ok=np.all(dist<=1,axis=1)
        if ok.any(): votes.append(n[ids[ok][np.argmin(np.sum(dist[ok]**2,axis=1))]])
    q=np.percentile(votes,[25,75]) if len(votes)>=5 else [np.nan,np.nan]
    result.append([round(q[0],2) if len(votes)>=5 else '',round(q[1],2) if len(votes)>=5 else '',t[i],h[i],n[i],len(votes),round(n[i]-np.median(votes),2) if len(votes)>=5 else ''])
with (out/'0029高空全程匹配.csv').open('w',encoding='utf-8-sig',newline='') as f:
    w=csv.writer(f);w.writerow(['参照P25','参照P75','起始秒','高度','实测转速','参照航次数','偏差']);w.writerows(result)
valid=[row for row in result if row[-1]!='']
for start,end in [(0,4180),(4180,4250),(4250,1e9),(0,1e9)]:
    vals=[row[-1] for row in valid if start<=row[2]<end]
    if vals:print(start,end,len(vals),sum(v<0 for v in vals),np.median(vals))
print('eligible',len(result))

