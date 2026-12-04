import csv
from pathlib import Path
import numpy as np
out=Path(__file__).resolve().parent
rows=[]
for p in sorted((out.parents[2]/'data/plane11/whole').glob('*.csv')):
    a=np.loadtxt(p,delimiter=',',skiprows=1,usecols=(1,2,3,4))
    blocks=a[:len(a)//16*16].reshape(-1,16,4)
    h,n,l,r=np.median(blocks,axis=1).T
    valid=np.isfinite(blocks).all((1,2))&(blocks!=0).any(2).all(1)
    for threshold in (4,6,8):
        last=-100
        for i in range(5,len(n)-15):
            dl=l[i-3]-l[i];dr=r[i-3]-r[i]
            if i-last<21 or min(dl,dr)<threshold:continue
            if h[i-5:i+16].min()<3000 or min(l[i-3],r[i-3])<70 or not valid[i-5:i+16].all():continue
            last=i
            y=n[i:i+16]-np.median(n[i-5:i-2])
            rows.append([p.stem,i,threshold,dl,dr,y[0],y.min(),np.argmin(y),np.median(y[-3:])])
with (out/'双发降速响应.csv').open('w',encoding='utf-8-sig',newline='') as f:
    w=csv.writer(f);w.writerow(['航次','触发秒','降幅门槛','左发降幅','右发降幅','当秒增量','最低增量','谷值相对秒','末段增量']);w.writerows(rows)
for th in (4,6,8):
    g=[v for v in rows if v[2]==th];a=np.array([v[5:] for v in g]);print(th,len(g),len(set(v[0] for v in g)),np.median(a,axis=0),sum(a[:,-1]<0),sum((a[:,0]>0)&(a[:,-1]<0)),sum(a[:,2]==15))
