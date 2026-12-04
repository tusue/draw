import csv
from pathlib import Path
import numpy as np
out=Path(__file__).resolve().parent
with (out.parent/'10秒窗口特征.csv').open(encoding='utf-8-sig') as f: rows=list(csv.DictReader(f))
def values(r):return [float(r[k]) for k in ['高度中位数','K1中位数','K2中位数','转速中位数']]
source=[r for r in rows if r['文件'].endswith('0005') and 2400<=int(r['相对起始秒'])<3240]
refs=[r for r in rows if r['文件'].endswith('0005') and (int(r['相对起始秒'])<2280 or int(r['相对起始秒'])>=3360)]
x=np.array(list(map(values,source)));y=np.array(list(map(values,refs)))
result=[]
for scope in ['前后合并','仅前段','仅后段']:
    for limits in [(100,1,1),(300,3,3)]:
        edges=[]
        for v in x:
            d=abs(y[:,:3]-v[:3])/limits
            idx=np.flatnonzero((d<=1).all(1))
            if scope!='前后合并':idx=np.array([j for j in idx if (int(refs[j]['相对起始秒'])<2280)==(scope=='仅前段')],dtype=int)
            edges.append(idx[np.argsort((d[idx]**2).sum(1),kind='stable')])
        owner={}
        def assign(i,seen):
            for j in edges[i]:
                if j in seen:continue
                seen.add(j)
                if j not in owner or assign(owner[j],seen):
                    owner[j]=i;return True
            return False
        for i in sorted(range(len(x)),key=lambda i:len(edges[i])):assign(i,set())
        deltas=[]
        for j,i in owner.items():
            delta=x[i,3]-y[j,3];deltas.append(delta)
            result.append([scope,*limits,source[i]['相对起始秒'],refs[j]['文件'],refs[j]['相对起始秒'],delta])
        print(scope.encode('unicode_escape'),limits,len(owner),sum(z<0 for z in deltas),np.median(deltas) if deltas else None,len({refs[j]['文件'] for j in owner}))
        assert len(set(owner.values()))==len(owner)
with (out/'0005航次内部对照.csv').open('w',encoding='utf-8-sig',newline='') as f:
    w=csv.writer(f);w.writerow(['参照范围','高度容差','左发容差','右发容差','目标秒','参照航次','参照秒','转速差']);w.writerows(result)

