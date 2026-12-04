import csv
from pathlib import Path
import numpy as np
out=Path(__file__).resolve().parent
with (out.parent/'10秒窗口特征.csv').open(encoding='utf-8-sig') as f: rows=list(csv.DictReader(f))
groups={}
for name in sorted(set(r['文件'] for r in rows)):
    a=np.array([[float(r[k]) for k in ['相对起始秒','高度中位数','K1中位数','K2中位数','转速中位数']] for r in rows if r['文件']==name])
    ids=[i for i in range(len(a)-11) if a[i+11,0]-a[i,0]==110 and np.all(a[i:i+12,1:4]>=[3000,70,70])]
    groups[name]=(a,np.array(ids,dtype=int))
result=[]
for name,(a,ids) in groups.items():
    for i in ids:
        if a[i,0]%120: continue
        target=a[i:i+12];refs=[]
        for other,(b,j) in groups.items():
            if other==name or not len(j):continue
            idx=j[:,None]+np.arange(12); dist=(b[idx,1:4]-target[:,1:4])/[300,3,3]
            good=np.all(abs(dist)<=1,axis=(1,2))
            if good.any():
                pick=idx[good][np.argmin(np.mean(dist[good]**2,axis=(1,2)))]
                refs.append(b[pick,4])
        if len(refs)>=3:
            res=target[:,4]-np.median(refs,axis=0)
            result.append([name,int(target[0,0]),len(refs),np.median(res),min(res),max(res),sum(res<0)])
with (out/'两分钟连续工况.csv').open('w',encoding='utf-8-sig',newline='') as f:
    w=csv.writer(f);w.writerow(['航次','起始秒','整段参照航次数','转速偏差中位数','最小偏差','最大偏差','偏低窗口数']);w.writerows(result)
print(len(result),len(set(r[0] for r in result)),sum(r[-1]==12 for r in result))
print(sorted([r for r in result if r[-1]==12],key=lambda r:r[3])[:4])
