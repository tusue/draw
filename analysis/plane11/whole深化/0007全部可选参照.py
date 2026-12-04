import csv
from pathlib import Path
import numpy as np
out=Path(__file__).resolve().parent
with (out.parent/'10秒窗口特征.csv').open(encoding='utf-8-sig') as f:
    a=np.array([[float(r[k]) for k in ['相对起始秒','高度中位数','K1中位数','K2中位数','转速中位数']] for r in csv.DictReader(f) if r['文件'].endswith('0007')])
src=a[(a[:,0]>=2280)&(a[:,0]<2400)]
hist=a[(a[:,0]+10<=2160)&(a[:,1:4]>=[3000,70,70]).all(1)]
result=[]
for row in src:
    ref=hist[(abs(hist[:,1:4]-row[1:4])<=[100,1,1]).all(1)]
    delta=row[4]-ref[:,4]
    result.append([int(row[0]),len(ref),int(ref[:,0].min()),int(ref[:,0].max()),delta.min(),np.median(delta),delta.max(),sum(delta<0)/len(delta)])
with (out/'0007全部可选参照.csv').open('w',encoding='utf-8-sig',newline='') as f:
    w=csv.writer(f);w.writerow(['目标秒','参照窗数','最早参照秒','最晚参照秒','最小偏差','中位偏差','最大偏差','偏低比例']);w.writerows(result)
v=np.array(result);print(v.astype(float));print('all',sum(v[:,6]<0),'median',sum(v[:,5]<0))
