import csv
from pathlib import Path
import numpy as np
out=Path(__file__).resolve().parent
with (out/'双发升速响应.csv').open(encoding='utf-8-sig') as f:
    events=[r for r in csv.DictReader(f) if r['三秒升幅分界']=='6']
features=[]; ordered=[]
for p in sorted((out.parents[2]/'data/plane11/whole').glob('*.csv')):
    a=np.loadtxt(p,delimiter=',',skiprows=1,usecols=(1,2,3,4))
    h,n,l,r=np.median(a[:len(a)//16*16].reshape(-1,16,4),axis=1).T
    for e in events:
        if e['航次']!=p.stem: continue
        i=int(e['触发秒'])
        features.append([h[i],float(e['事前转速']),l[i-3],r[i-3],l[i]-l[i-3],r[i]-r[i-3]])
        ordered.append(e)
x=np.array(features); names=np.array([e['航次'] for e in ordered])
y=np.array([float(e['峰值相对事前变化']) for e in ordered])
rows=[]
for scale in (1,1.5,2):
    for j,e in enumerate(ordered):
        d=abs(x-x[j])/(np.array([1000,5000,5,5,3,3])*scale)
        ids=np.flatnonzero((d<=1).all(1)&(names!=names[j]))
        best=[]
        for peer in np.unique(names[ids]):
            group=ids[names[ids]==peer]
            best.append(group[np.argmin((d[group]**2).sum(1))])
        ref=np.median(y[best]) if len(best)>=3 else None
        rows.append([names[j],e['触发秒'],scale,*x[j],y[j],len(best),ref,None if ref is None else y[j]-ref])
with (out/'升速事件条件对照.csv').open('w',encoding='utf-8-sig',newline='') as f:
    w=csv.writer(f);w.writerow(['航次','触发秒','容差倍数','高度','事前转速','事前左发','事前右发','左发三秒升幅','右发三秒升幅','峰值增量','参照航次数','参照增量中位数','增量偏差']);w.writerows(rows)
for s in (1,1.5,2):
    group=[v for v in rows if v[2]==s]
    print(s,sum(v[-1]!=None for v in group),[v[3:] for v in group if v[0].endswith('0040') and v[1]=='4230'])
assert len(rows)==3*261
