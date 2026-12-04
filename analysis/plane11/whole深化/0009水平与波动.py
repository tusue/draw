import csv
from pathlib import Path
import numpy as np
out=Path(__file__).resolve().parent
with (out.parent/'10秒窗口特征.csv').open(encoding='utf-8-sig') as f:
 a=np.array([[float(r[k]) for k in ['相对起始秒','高度中位数','K1中位数','K2中位数','转速中位数','转速四分位距']] for r in csv.DictReader(f) if r['文件'].endswith('0009')])
hist=a[(a[:,0]+10<=4200)&(a[:,1:4]>=[3000,70,70]).all(1)]
rows=[]
for target in a[(a[:,0]>=4320)&(a[:,0]<4440)]:
 ref=hist[(abs(hist[:,1:4]-target[1:4])<=[100,1,1]).all(1)]
 groups=np.split(ref,np.flatnonzero(np.diff(ref[:,0])!=10)+1)
 med=np.array([np.median(g[:,4:],axis=0) for g in groups])
 lo,center,hi=np.percentile(med,[10,50,90],axis=0)
 rows.append([target[0],len(groups),target[4],lo[0],center[0],hi[0],target[5],lo[1],center[1],hi[1]])
with (out/'0009水平与波动.csv').open('w',encoding='utf-8-sig',newline='') as f:
 w=csv.writer(f);w.writerow(['起始秒','参照段数','实测转速','转速P10','转速P50','转速P90','实测四分位距','四分位距P10','四分位距P50','四分位距P90']);w.writerows(rows)
v=np.array(rows);print(len(v),sum(v[:,2]<v[:,3]),sum(v[:,6]>v[:,9]),sum(v[:,6]<v[:,7]),np.median(v[:,[2,4,6,8]],axis=0),v[v[:,2]<v[:,3],0])
