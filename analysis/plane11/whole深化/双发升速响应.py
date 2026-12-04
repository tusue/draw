import csv
from pathlib import Path
import numpy as np
out=Path(__file__).resolve().parent
events=[]
for p in sorted((out.parents[2]/'data/plane11/whole').glob('*.csv')):
    a=np.loadtxt(p,delimiter=',',skiprows=1,usecols=(1,2,3,4))
    blocks=a[:len(a)//16*16].reshape(-1,16,4)
    h,n,l,r=np.median(blocks,axis=1).T
    good=np.isfinite(blocks).all((1,2))&(blocks!=0).any(2).all(1)
    for threshold in (4,6,8):
        last=-100
        for i in range(5,len(n)-16):
            if i-last<21 or min(l[i]-l[i-3],r[i]-r[i-3])<threshold: continue
            region=slice(i-5,i+16)
            if not good[region].all() or h[region].min()<3000 or min(l[i-3],r[i-3])<70: continue
            last=i
            baseline=np.median(n[i-5:i-2])
            peak=i+np.argmax(n[i:i+16])
            tail=np.median(n[i+13:i+16])
            events.append([p.stem,threshold,i,baseline,n[peak]-baseline,peak-i,n[peak]-tail,tail-baseline])
with (out/'双发升速响应.csv').open('w',encoding='utf-8-sig',newline='') as f:
    w=csv.writer(f);w.writerow(['航次','三秒升幅分界','触发秒','事前转速','峰值相对事前变化','达峰秒数','峰值至末段回落','末段相对事前变化']);w.writerows(events)
for th in [4,6,8]:
    rows=[r for r in events if r[1]==th]; x=np.array([r[4:] for r in rows])
    print(th,len(rows),len(set(r[0] for r in rows)),np.median(x,axis=0),sum(x[:,-1]>0))
    if th==6: print('0040', [r[2:] for r in rows if r[0].endswith('0040') and 4210<=r[2]<=4240])
