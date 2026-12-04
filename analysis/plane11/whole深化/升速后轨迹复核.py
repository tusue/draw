import csv
from pathlib import Path
import numpy as np
out=Path(__file__).resolve().parent
with (out/'升速事件条件对照.csv').open(encoding='utf-8-sig') as f:
    rows=[r for r in csv.DictReader(f) if float(r['容差倍数'])==1]
paths={}
for p in (out.parents[2]/'data/plane11/whole').glob('*.csv'):
    a=np.loadtxt(p,delimiter=',',skiprows=1,usecols=(3,4))
    sec=np.median(a[:len(a)//16*16].reshape(-1,16,2),axis=1)
    for r in rows:
        if r['航次']==p.stem:
            i=int(r['触发秒']); paths[(p.stem,i)]=sec[i:i+16]-sec[i]
trajectory=np.array([paths[r['航次'],int(r['触发秒'])] for r in rows])
cols=['高度','事前转速','事前左发','事前右发','左发三秒升幅','右发三秒升幅']
x=np.array([[float(r[c]) for c in cols] for r in rows])
y=np.array([float(r['峰值增量']) for r in rows])
names=np.array([r['航次'] for r in rows])
result=[]
for i,r in enumerate(rows):
    d=abs(x-x[i])/[1000,5000,5,5,3,3]
    rms=np.sqrt(np.mean((trajectory-trajectory[i])**2,axis=(1,2)))
    for limit in [2,3,5]:
        ids=np.flatnonzero((names!=names[i])&(d<=1).all(1)&(rms<=limit))
        best=[]
        for k in np.unique(names[ids]):
            g=ids[names[ids]==k]; best.append(g[np.argmin((d[g]**2).sum(1)+(rms[g]/limit)**2)])
        diff=y[i]-np.median(y[best]) if len(best)>=3 else ''
        result.append([names[i],r['触发秒'],limit,len(best),diff])
with (out/'升速后轨迹复核.csv').open('w',encoding='utf-8-sig',newline='') as f:
    w=csv.writer(f);w.writerow(['航次','触发秒','双发轨迹均方根差上限','参照航次数','峰值增量偏差']);w.writerows(result)
for limit in [2,3,5]:
    group=[r for r in result if r[2]==limit];print(limit,sum(r[-1]!='' for r in group),[(r[0][-4:],r[3],r[4]) for r in group if (r[0][-4:],r[1]) in [('0037','4204'),('0034','3068'),('0040','4230')]])
