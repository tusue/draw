import csv
from pathlib import Path
import numpy as np
out=Path(__file__).resolve().parent
with (out.parent/'10秒窗口特征.csv').open(encoding='utf-8-sig') as f: rows=list(csv.DictReader(f))
records=[];tested=0
for name in sorted(set(r['文件'] for r in rows)):
    a=np.array([[float(r[k]) for k in ['相对起始秒','高度中位数','K1中位数','K2中位数','转速中位数']] for r in rows if r['文件']==name])
    high=(a[:,1:4]>=[3000,70,70]).all(1)
    for i in np.flatnonzero(high&(a[:,0]%120==0)):
        b=a[i:i+12]
        if len(b)!=12 or b[-1,0]-b[0,0]!=110 or not high[i:i+12].all():continue
        tested+=1
        js=np.flatnonzero(high&(a[:,0]+10<=b[0,0]-120))
        edges=[]
        for v in b:
            dist=abs(a[js,1:4]-v[1:4])/[100,1,1]
            ok=(dist<=1).all(1);edges.append(js[ok][np.argsort((dist[ok]**2).sum(1))])
        owner={}
        def assign(k,seen):
            for j in edges[k]:
                if j in seen:continue
                seen.add(j)
                if j not in owner or assign(owner[j],seen):owner[j]=k;return True
            return False
        for k in sorted(range(12),key=lambda k:len(edges[k])):assign(k,set())
        if len(owner)==12:
            delta=np.array([b[k,4]-a[j,4] for j,k in owner.items()])
            records.append([name,int(b[0,0]),np.median(delta),min(delta),max(delta),sum(delta<0)])
with (out/'全航次自身历史两分钟.csv').open('w',encoding='utf-8-sig',newline='') as f:
    w=csv.writer(f);w.writerow(['航次','起始秒','偏差中位数','最小偏差','最大偏差','偏低窗口数']);w.writerows(records)
print(tested,len(records),len(set(v[0] for v in records)),sum(v[-1]==12 for v in records))
print(sorted((v for v in records if v[-1]==12),key=lambda v:v[2])[:3])
