import csv
from pathlib import Path
import numpy as np
out=Path(__file__).resolve().parent
rows=[]
for p in sorted((out.parents[2]/'data/plane11/whole').glob('*.csv')):
    raw=np.loadtxt(p,delimiter=',',skiprows=1,usecols=(1,2,3,4))
    blocks=raw[:len(raw)//16*16].reshape(-1,16,4)
    h,n,l,r=np.median(blocks,axis=1).T
    valid=np.isfinite(blocks).all((1,2))&(blocks!=0).any(2).all(1)
    last=-100
    for i in range(5,len(n)):
        if i-last<21 or min(l[i]-l[i-3],r[i]-r[i-3])<6:continue
        if not valid[i-5:i+1].all() or h[i-5:i+1].min()<3000 or min(l[i-3],r[i-3])<70:continue
        last=i
        rows.append(dict(航次=p.stem,触发秒=str(i),高度=h[i],事前转速=np.median(n[i-5:i-2]),事前左发=l[i-3],事前右发=r[i-3],左发三秒升幅=l[i]-l[i-3],右发三秒升幅=r[i]-r[i-3]))
names=np.array([r['航次'] for r in rows])
cols=['高度','事前转速','事前左发','事前右发','左发三秒升幅','右发三秒升幅']
x=np.array([[float(r[k]) for k in cols] for r in rows])
dip=np.zeros(len(rows))
for p in sorted((out.parents[2]/'data/plane11/whole').glob('*.csv')):
    a=np.loadtxt(p,delimiter=',',skiprows=1,usecols=2)
    sec=np.median(a[:len(a)//16*16].reshape(-1,16),axis=1)
    for i in np.flatnonzero(names==p.stem):
        t=int(rows[i]['触发秒']);dip[i]=sec[t]-np.median(sec[t-5:t-2])
result=[]
for i,r in enumerate(rows):
    dist=np.abs(x-x[i])/[1000,5000,5,5,3,3]
    for mode,mask in [('此前航次',names<names[i]),('留一航次',names!=names[i])]:
        ids=np.flatnonzero(mask&(dist<=1).all(1));best=[]
        for name in np.unique(names[ids]):
            g=ids[names[ids]==name];best.append(g[np.argmin((dist[g]**2).sum(1))])
        ref=np.median(dip[best]) if len(best)>=3 else None
        result.append([names[i],r['触发秒'],mode,len(best),dip[i],ref,None if ref is None else dip[i]-ref])
with (out/'触发当秒历史参照.csv').open('w',encoding='utf-8-sig',newline='') as f:
    w=csv.writer(f);w.writerow(['航次','触发秒','参照范围','参照航次数','当秒实际增量','参照增量','偏差']);w.writerows(result)
for mode in ['此前航次','留一航次']:
    group=[v for v in result if v[2]==mode]; valid=[v for v in group if v[-1] is not None]
    print(len(valid),len(set(v[0] for v in valid)),[v[3:] for v in group if v[0].endswith('0005') and v[1]=='4615'],sorted(valid,key=lambda v:v[-1])[0])
assert len(result)==2*len(rows)
print(len(rows))

