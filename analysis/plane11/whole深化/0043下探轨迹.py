import csv
from pathlib import Path
import numpy as np
out=Path(__file__).resolve().parent
with (out/'历史参照逐一剔除.csv').open(encoding='utf-8-sig') as f:
    event=next(r for r in csv.DictReader(f) if r['航次'].endswith('0043') and r['触发秒']=='3743')
keys=[('0043',3743)]+[(v.split(':')[0],int(v.split(':')[1])) for v in event['参照航次及秒'].split('|')]
series=[]
for name,i in keys:
    p=next((out.parents[2]/'data/plane11/whole').glob('*'+name+'.csv'))
    a=np.loadtxt(p,delimiter=',',skiprows=1,usecols=(2,3,4))
    window=a[16*(i-15):16*(i+31)].reshape(46,16,3)
    sec=np.median(window,axis=1)
    series.append(sec-np.median(sec[10:13],axis=0))
series=np.array(series)
with (out/'0043下探轨迹.csv').open('w',encoding='utf-8-sig',newline='') as f:
    w=csv.writer(f);w.writerow(['相对秒','信号','实际增量','参照P10','参照中位数','参照P90','偏差'])
    for j,t in enumerate(range(-15,31)):
        for k,label in enumerate(['N_TC','K1','K2']):
            lo,ref,hi=np.percentile(series[1:,j,k],[10,50,90]); val=series[0,j,k]
            w.writerow([t,label,val,lo,ref,hi,val-ref])
lo,med,hi=np.percentile(series[1:], [10,50,90],axis=0)
for k in range(3):
    mask=series[0,:,k]<lo[:,k]
    print(k,[(s-15,e-16) for s,e in np.flatnonzero(np.diff(np.r_[False,mask,False])).reshape(-1,2)])
v=series[0,:,0]-med[:,0]
print('min',v.argmin()-15,v.min(),'sample',[(t,round(v[t+15])) for t in [-3,-2,-1,0,1,2,3,5,10,15,30]])
