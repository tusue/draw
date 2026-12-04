import csv
from pathlib import Path
import numpy as np
out=Path(__file__).resolve().parent
def read(p):
    with p.open(encoding='utf-8-sig') as f:return list(csv.DictReader(f))
lookup={(r['文件'][-4:],int(r['相对起始秒'])):np.array([float(r[k]) for k in ['高度中位数','K1中位数','K2中位数','转速中位数']]) for r in read(out.parent/'10秒窗口特征.csv')}
result=[]; used={}
for r in read(out/'0005固定航次轨迹.csv'):
    if int(r['时长秒'])!=120:continue
    peer=r['参照航次'];s=int(r['目标起始秒']);q=int(r['参照起始秒'])
    for offset in range(0,120,10):
        diff=lookup['0005',s+offset]-lookup[peer,q+offset]
        result.append([s+offset,peer,q+offset,*diff]);used.setdefault(peer,[]).append(q+offset)
with (out/'0005匹配平衡明细.csv').open('w',encoding='utf-8-sig',newline='') as f:
    w=csv.writer(f);w.writerow(['目标秒','参照航次','参照秒','高度差','左发差','右发差','转速差']);w.writerows(result)
for peer,ids in used.items():
    d=np.array([r[3:] for r in result if r[1]==peer]);print(peer,len(ids),len(set(ids)),np.median(d,axis=0))
for tol in [[150,1.5,1.5],[100,1,1],[50,.5,.5]]:
    good=[r for r in result if (abs(np.array(r[3:6]))<=tol).all()]
    print(tol,len(good),len(set(r[0] for r in good)),np.median([r[-1] for r in good]) if good else None)
assert len(result)==324
