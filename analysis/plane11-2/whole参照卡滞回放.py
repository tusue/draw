import csv
from pathlib import Path
import numpy as np
from collections import defaultdict
out=Path("analysis/plane11-2")
whole={int(p.stem[-4:]) for p in Path("data/plane11/whole").glob("*.csv")}
runs={}
for p in sorted(Path("data/plane11-2").glob("*.csv")):
 r=int(p.stem[-4:]); a=np.loadtxt(p,delimiter=",",skiprows=1,usecols=(1,2,3,4)); b=a[:len(a)//160*160].reshape(-1,160,4); valid=np.isfinite(b).all((1,2))&(b!=0).any(2).all(1)
 h,n,l,k=np.median(b,axis=1).T
 delta=np.median(b[:,-16:,0],1)-np.median(b[:,:16,0],1)
 keys=list(zip(h//1000,l//5,k//5,np.sign(delta)*(abs(delta)>50)))
 g=defaultdict(list)
 for key,v,ok in zip(keys,n,valid):
  if ok:g[key].append(v)
 runs[r]=(keys,n,valid,{key:np.median(v) for key,v in g.items() if len(v)>=3})
rows=[]
for r,(keys,n,valid,_) in runs.items():
 pool=whole-{16,31,r}; baseline=defaultdict(list)
 for j in pool:
  for k,v in runs[j][3].items():baseline[k].append(v)
 ref=np.array([np.median(baseline[k]) if len(baseline[k])>=3 else np.nan for k in keys])
 ok=valid&(ref>=10000); low=ok&(n<ref*.1)
 d=np.diff(np.r_[False,low,False].astype(int)); starts=np.where(d==1)[0]; ends=np.where(d==-1)[0]; events=[(i,j) for i,j in zip(starts,ends) if j-i>=3]
 rows.append([r,'whole' if r in whole else 'broken',int(r in (16,31)),len(pool),sum(valid),sum(ok),len(events),10*(events[0][0]+3) if events else '',max([10*(j-i) for i,j in events],default=0) if any(ok) else ''])
with (out/'whole参照卡滞回放.csv').open('w',encoding='utf-8-sig',newline='') as f:
 w=csv.writer(f);w.writerow('轮次 来源 已知注入 参考轮数 有效窗 高转速参考可评窗 低速事件数 首次提示秒 最长持续秒'.split());w.writerows(rows)
print('hits',[x for x in rows if x[6] or x[2]]);print('coverage',[(g,len([x for x in rows if x[1]==g]),sum(x[5]>0 for x in rows if x[1]==g)) for g in ['whole','broken']])
