import csv
from datetime import datetime
from pathlib import Path
import numpy as np
out=Path(__file__).resolve().parent
with (out/'全部航次高空对照.csv').open(encoding='utf-8-sig') as f:rows=list(csv.DictReader(f))
def slope(t,y):
    return np.median([(y[j]-y[i])/(t[j]-t[i]) for j in range(len(t)) for i in range(j)])
result=[]
for n in [5,8,10]:
    g=sorted([r for r in rows if int(r['最低参照航次数'])==n and r['转速偏差中位数']!=''],key=lambda r:r['航次'])
    dates=[datetime.strptime('_'.join(r['航次'].split('_')[2:4]),'%Y%m%d_%H%M%S') for r in g]
    t=np.array([(v-dates[0]).total_seconds()/86400 for v in dates]);y=np.array([float(r['转速偏差中位数']) for r in g])
    loo=[slope(np.delete(t,i),np.delete(y,i)) for i in range(len(t))]
    ranks=lambda v: np.array([sum(v<x)+(sum(v==x)+1)/2 for x in v])
    result.append([n,len(g),slope(t,y),min(loo),max(loo),np.corrcoef(ranks(t),ranks(y))[0,1],np.median(y[:len(y)//2]),np.median(y[len(y)//2:])])
with (out/'航次日期趋势.csv').open('w',encoding='utf-8-sig',newline='') as f:
    w=csv.writer(f);w.writerow(['最低参照航次数','航次数','稳健斜率每天','排除单个评分最低斜率','排除单个评分最高斜率','日期偏差秩相关','前半偏差中位数','后半偏差中位数']);w.writerows(result)
for r in result:print(np.round(r,2))
