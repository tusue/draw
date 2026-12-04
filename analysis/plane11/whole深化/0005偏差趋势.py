import csv
from pathlib import Path
import numpy as np
out=Path(__file__).resolve().parent
def read(n):
    with (out/n).open(encoding='utf-8-sig') as f:return list(csv.DictReader(f))
groups={}
for r in read('0005匹配平衡明细.csv'):
    groups.setdefault(r['参照航次'],{})[int(r['目标秒'])]=float(r['转速差'])
groups={k:v for k,v in groups.items() if len(v)==84}
a={int(r['目标秒']):float(r['转速差']) for r in read('0005一对一对照.csv') if r['参照范围']=='所有其他航次' and float(r['高度容差'])==100}
groups['一对一']=a
rows=[]
for name,v in groups.items():
    blocks=np.array([np.median([v[t] for t in range(s,s+120,10)]) for s in range(2400,3240,120)])
    slope=np.median([(blocks[j]-blocks[i])/(2*(j-i)) for i in range(7) for j in range(i+1,7)])
    rows.append([name,*blocks,slope,blocks[-1]-blocks[0]])
with (out/'0005偏差趋势.csv').open('w',encoding='utf-8-sig',newline='') as f:
    w=csv.writer(f);w.writerow(['参照']+[f'{s}至{s+2}分钟' for s in range(40,54,2)]+['稳健斜率每分钟','末段减首段']);w.writerows(rows)
for r in rows:print(r[0].encode('unicode_escape'),np.round(r[1:],1))
