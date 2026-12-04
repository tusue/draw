import csv
from pathlib import Path
import numpy as np
out=Path(__file__).resolve().parent
def read(p):
    with p.open(encoding='utf-8-sig') as f:return list(csv.DictReader(f))
windows=read(out.parent/'10秒窗口特征.csv')
groups={name:np.array([[float(r[k]) for k in ['相对起始秒','高度中位数','K1中位数','K2中位数','转速中位数']] for r in windows if r['文件']==name]) for name in sorted(set(r['文件'] for r in windows))}
result=[]
for row in read(out/'全航次自身历史两分钟.csv'):
    name=row['航次'];start=int(row['起始秒']);a=groups[name]
    hist=a[(a[:,0]+10<=start-120)&(a[:,1:4]>=[3000,70,70]).all(1)]
    values=[]
    for target in a[(a[:,0]>=start)&(a[:,0]<start+120)]:
        ref=hist[(abs(hist[:,1:4]-target[1:4])<=[100,1,1]).all(1)]
        segments=np.split(ref,np.flatnonzero(np.diff(ref[:,0])!=10)+1)
        med=np.array([np.median(seg[:,4]) for seg in segments])
        values.append([len(ref),len(med),target[4]-np.median(ref[:,4]),target[4]-np.median(med)])
    v=np.array(values)
    result.append([name,start,int(v[:,1].min()),np.median(v[:,1]),sum(v[:,2]<0),sum(v[:,3]<0),np.median(v[:,2]),np.median(v[:,3])])
with (out/'历史参照时段等权.csv').open('w',encoding='utf-8-sig',newline='') as f:
    w=csv.writer(f);w.writerow(['航次','起始秒','最少参照段','参照段数中位数','按窗偏低数','按段偏低数','按窗偏差中位数','按段偏差中位数']);w.writerows(result)
print('full',sum(r[4]==12 for r in result),sum(r[5]==12 for r in result))
print('target',[r for r in result if r[0].endswith('0007') and r[1]==2280])
print('top',sorted([r for r in result if r[5]==12 and r[2]>=3],key=lambda r:r[-1])[:2])
