import csv
from pathlib import Path
import numpy as np
out=Path(__file__).resolve().parent
def stable(b):
    h,n,l,r=b.T
    return h.min()>=3000 and min(l.min(),r.min())>=70 and np.ptp(h)<=200 and max(np.ptp(l),np.ptp(r))<=3
rows=[]
t=np.arange(1024)/16
for p in sorted((out.parents[2]/'data/plane11/whole').glob('*.csv')):
    a=np.loadtxt(p,delimiter=',',skiprows=1,usecols=(1,2,3,4))
    for i in range(0,len(a)-1023,1024):
        b=a[i:i+1024];past=b[:512]
        if not stable(past):continue
        y=past[:,1];future=b[512:,1];u=t[:512]
        clean=y-np.polyval(np.polyfit(u,y,1),u)
        bins=np.arange(320,367);amp=abs(np.fft.rfft(clean*np.hanning(512),16384))
        freq=bins[np.argmax(amp[bins])]/1024
        X=np.column_stack([np.cos(2*np.pi*freq*t),np.sin(2*np.pi*freq*t)])
        wave=X@np.linalg.lstsq(X[:512],clean,rcond=None)[0]
        level=np.mean(y[-48:]);pred=level+wave[512:]-np.mean(wave[464:512])
        rmse=lambda z: np.sqrt(np.mean((future-z)**2))
        rows.append([p.stem,i/16,stable(b),rmse(level),rmse(pred),rmse(y[-1])])
with (out/'原始转速32秒预测.csv').open('w',encoding='utf-8-sig',newline='') as f:
    w=csv.writer(f);w.writerow(['航次','起始秒','整段平稳','末3秒均值RMSE','增加周期RMSE','末采样值RMSE']);w.writerows(rows)
for g in [rows,[r for r in rows if r[2]],[r for r in rows if not r[2]]]:
    v=np.array([r[3:] for r in g]);print(len(g),sum(v[:,1]<v[:,0]),np.median(1-v[:,1]/v[:,0]),np.median(v,axis=0))
