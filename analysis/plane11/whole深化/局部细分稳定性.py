import csv
from pathlib import Path
import numpy as np
out=Path(__file__).resolve().parent
with (out/'预测区间评分.csv').open(encoding='utf-8-sig') as f: src=list(csv.DictReader(f))
rows=[]
for name in sorted(set(r['航次'] for r in src)):
    g=[r for r in src if r['航次']==name]
    def select(local):
        return [r for r in g if r['方法']==('联合分组' if local and int(r['状态'])<5 else '双发分组')]
    a,b=select(False),select(True)
    size=sum(int(r['起点数']) for r in a)
    sa,sb=[sum(float(r['区间评分和']) for r in group) for group in (a,b)]
    rows.append([name,size,sa,sb,1-sb/sa])
def gain(g):
    return 100*(1-sum(v[3] for v in g)/sum(v[2] for v in g))
with (out/'局部细分逐航次稳定性.csv').open('w',encoding='utf-8-sig',newline='') as f:
    w=csv.writer(f);w.writerow(['航次','起点数','基准平均分','局部细分平均分','本航次改善百分比','排除此航次整体改善百分比'])
    for i,(n,k,a,b,z) in enumerate(rows):w.writerow([n,k,a/k,b/k,100*z,gain(rows[:i]+rows[i+1:])])
print('halves',gain(rows[:8]),gain(rows[8:]),'median',np.median([100*r[-1] for r in rows]))
print('removals',sorted((gain(rows[:i]+rows[i+1:]),r[0][-4:]) for i,r in enumerate(rows))[::15])
print('extremes',sorted((100*r[-1],r[0][-4:]) for r in rows)[::15])
assert len(rows)==16 and sum(r[1] for r in rows)==64763
