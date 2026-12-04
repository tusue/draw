import csv
from pathlib import Path
import numpy as np
out=Path(__file__).resolve().parent
def read(name):
    with (out/name).open(encoding='utf-8-sig') as f:return list(csv.DictReader(f))
events=[v for v in read('滞后残差连续事件.csv') if int(v['持续秒数'])>=4]
summary=[]
for r in read('滞后历史回放.csv'):
    group=[e for e in events if e['航次']==r['航次']]
    hours=int(r['有效秒数'])/3600
    down=sum(int(e['方向'])<0 for e in group)
    summary.append([r['航次'],int(r['训练航次数']),hours,len(group),down,len(group)-down,len(group)/hours,down/hours])
with (out/'逐航次复核工作量.csv').open('w',encoding='utf-8-sig',newline='') as f:
    w=csv.writer(f);w.writerow(['航次','历史训练航次数','有效小时','候选段','下探段','上冲段','每小时段数','每小时下探数']);w.writerows(summary)
assert sum(r[3] for r in summary)==len(events)==62
print('top',sorted(summary,key=lambda r:r[3],reverse=True)[:5])
print('zeros',sum(r[3]==0 for r in summary),'median',np.median([r[6] for r in summary]))
for group in [summary[:5],summary[5:]]:
 print('group',sum(v[3] for v in group),sum(v[2] for v in group))
