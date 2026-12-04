import csv
from pathlib import Path
import numpy as np
out=Path(__file__).resolve().parent
with (out/'升速事件条件对照.csv').open(encoding='utf-8-sig') as f:
    rows=[r for r in csv.DictReader(f) if float(r['容差倍数'])==1]
speed={}; paths={}
for p in (out.parents[2]/'data/plane11/whole').glob('*.csv'):
    a=np.loadtxt(p,delimiter=',',skiprows=1,usecols=(2,3,4))
    sec=np.median(a[:len(a)//16*16].reshape(-1,16,3),axis=1)
    for r in rows:
        if r['航次']==p.stem:
            i=int(r['触发秒']); paths[(p.stem,i)]=sec[i:i+16,1:]-sec[i,1:]; speed[(p.stem,i)]=sec[i-5:i+16,0]-float(r['事前转速'])
trajectory=np.array([paths[r['航次'],int(r['触发秒'])] for r in rows])
cols=['高度','事前转速','事前左发','事前右发','左发三秒升幅','右发三秒升幅']
x=np.array([[float(r[c]) for c in cols] for r in rows])
y=np.array([float(r['峰值增量']) for r in rows])
names=np.array([r['航次'] for r in rows])
responses=np.array([speed[r['航次'],int(r['触发秒'])] for r in rows])
records=[]
for j,r in enumerate(rows):
    d=abs(x-x[j])/[1000,5000,5,5,3,3]
    rms=np.sqrt(np.mean((trajectory-trajectory[j])**2,axis=(1,2)))
    ids=np.flatnonzero((names!=names[j])&(d<=1).all(1)&(rms<=2))
    best=[]
    for k in np.unique(names[ids]):
        g=ids[names[ids]==k];best.append(g[np.argmin((d[g]**2).sum(1)+(rms[g]/2)**2)])
    if len(best)<3:continue
    ref=np.median(responses[best],axis=0)
    aligned=responses[j]-responses[j,5]
    peer_aligned=responses[best]-responses[best,5,None]
    after=aligned-np.median(peer_aligned,axis=0)
    for t in range(-5,16):
        k=t+5
        records.append([names[j],r['触发秒'],t,len(best),responses[j,k],ref[k],responses[j,k]-ref[k],after[k]])
with (out/'前后分段响应.csv').open('w',encoding='utf-8-sig',newline='') as f:
    w=csv.writer(f);w.writerow(['航次','触发秒','相对秒','参照数','实测增量','参照增量','事前基准偏差','触发点基准偏差']);w.writerows(records)
assert len(records)==129*21
for name,time in [('0005','4615'),('0040','4265')]:
    v=[r for r in records if r[0].endswith(name) and r[1]==time]
    print(name,[(r[2],r[-2],r[-1]) for r in v if r[2] in [-3,-2,-1,0,3,8,15]])
    print('tail',np.median([r[-1] for r in v[-3:]]),'early actual reference',v[5][4:6])
