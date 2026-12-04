import csv
from pathlib import Path
import numpy as np
out=Path(__file__).resolve().parent
root=out.parents[2]/'data/plane11/whole'
time=np.arange(160)/16
time-=time.mean()
records=[]
for file in sorted(root.glob('*.csv')):
    a=np.loadtxt(file,delimiter=',',skiprows=1,usecols=(1,2,3,4))
    b=a[:len(a)//160*160].reshape(-1,160,4)
    m=np.median(b,axis=1)
    keep=(m[:,0]>=3000)&(m[:,2]>=70)&(m[:,3]>=70)&(b!=0).any(2).all(1)
    idx=np.flatnonzero(keep)
    y=b[idx,:,1]
    slope=(y*time).sum(1)/(time*time).sum()
    residual=y-y.mean(1)[:,None]-slope[:,None]*time
    sd=y.std(1); noise=residual.std(1)
    for j,i in enumerate(idx):
        records.append([file.stem,int(i*10),sd[j],slope[j],noise[j],np.median(abs(np.diff(y[j]))),1-(noise[j]/sd[j])**2 if sd[j] else 0, np.ptp(b[i,:,0]), np.ptp(b[i,:,2]), np.ptp(b[i,:,3])])
with (out/'高空窗内去趋势.csv').open('w',encoding='utf-8-sig',newline='') as f:
    w=csv.writer(f);w.writerow(['航次','起始秒','原始标准差','线性斜率每秒','去趋势标准差','相邻采样绝对差中位数','线性趋势解释方差比例','高度极差','左发极差','右发极差']);w.writerows(records)
for col in [2,4,5,6]:
    groups=sorted([(np.median([r[col] for r in records if r[0]==name]),name[-4:]) for name in sorted(set(r[0] for r in records))],reverse=True)
    print(col,groups[:3])
v=[r for r in records if r[0].endswith('0040')]
print('0040',len(v),np.median(np.array([r[2:] for r in v]),axis=0))
print('peak',max(v,key=lambda r:r[4]))

