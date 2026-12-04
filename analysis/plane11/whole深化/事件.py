import csv
from pathlib import Path
import numpy as np
out=Path(__file__).resolve().parent
files=sorted((out.parents[2]/'data/plane11/whole').glob('*.csv'))
def spans(mask):
    return np.flatnonzero(np.diff(np.r_[False,mask,False])).reshape(-1,2)
def save(name,rows):
    with (out/name).open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
events=[]; summaries=[]
for f in files:
    a=np.loadtxt(f,delimiter=',',skiprows=1,usecols=(1,2,3,4))
    h,n,l,r=a.T
    valid=np.isfinite(a).all(1)&(a!=0).any(1)
    low=valid&(l<3)&(r<3)
    for cutoff in (55000,60000,65000):
        high=low&(n>cutoff)
        parts=spans(high); lengths=(parts[:,1]-parts[:,0])/16
        summaries.append(dict(航次=f.stem,转速分界=cutoff,双发低速秒数=low.sum()/16,高速占比=high.sum()/low.sum(),段数=len(parts),持续至少10秒段数=(lengths>=10).sum(),最长秒数=max(lengths,default=0)))
        if cutoff!=60000: continue
        for start,end in parts:
            events.append(dict(航次=f.stem,起始秒=start/16,结束秒=end/16,持续秒=(end-start)/16,转速中位数=np.median(n[start:end]),高度中位数=np.median(h[start:end]),结束原因=('文件结束' if end==len(n) else '无效点' if not valid[end] else '发动机越过分界' if not low[end] else '冷却器降至分界')))
        assert sum(lengths)==high.sum()/16
save('连续高速片段.csv',events);save('分界敏感性.csv',summaries)
