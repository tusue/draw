import csv
from pathlib import Path
import numpy as np
out=Path(__file__).resolve().parent
signals={}
for path in sorted((out.parents[2]/'data/plane11/whole').glob('*.csv')):
    n=np.loadtxt(path,delimiter=',',skiprows=1,usecols=2)
    signals[path.stem[-4:]]=np.median(n[:len(n)//16*16].reshape(-1,16),axis=1)
def curve(key,t):
    n=signals[key]
    return n[t-3:t+16]-np.median(n[t-5:t-2])
with (out/'历史参照逐一剔除.csv').open(encoding='utf-8-sig') as f:
    events=list(csv.DictReader(f))
rows=[]
for e in events:
    i=int(e['触发秒']); name=e['航次'][-4:]
    y=curve(name,i)
    refs=[curve(k,int(t)) for k,t in (v.split(':') for v in e['参照航次及秒'].split('|'))]
    lo,hi=np.percentile(refs,[10,90],axis=0)
    for duration in [2,4,6]:
        found=None
        for j in range(duration,len(y)):
            if all(y[j-duration:j]<lo[j-duration:j]) and y[j]>hi[j]:
                found=j-3;break
        rows.append([name,i,len(refs),duration,found])
with (out/'下探反弹全事件回放.csv').open('w',encoding='utf-8-sig',newline='') as f:
    w=csv.writer(f);w.writerow(['航次','触发秒','历史参照数','连续低位秒数要求','首次反弹相对秒']);w.writerows(rows)
for k in (3,5,8):
    for d in (2,4,6):
        g=[r for r in rows if r[2]>=k and r[3]==d]
        hit=[r for r in g if r[-1]!=None]
        print(k,d,len(g),len(hit),len(set(r[0] for r in hit)),[(r[0],r[1],r[-1]) for r in hit] if d==6 else '')
assert len(rows)==498
