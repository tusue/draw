import csv
from pathlib import Path
import numpy as np
out=Path(__file__).resolve().parent
with (out/'平稳段周期特征.csv').open(encoding='utf-8-sig') as f: windows=list(csv.DictReader(f))
t=np.arange(1024)/16
def detrend(z):
    u=t[:len(z)]
    return z-np.polyval(np.polyfit(u,z,1),u)
rows=[]
for p in sorted((out.parents[2]/'data/plane11/whole').glob('*.csv')):
    n=np.loadtxt(p,delimiter=',',skiprows=1,usecols=2)
    for r in windows:
        if r['航次']!=p.stem:continue
        i=int(float(r['起始秒']))*16
        train=detrend(n[i:i+512]);obs=detrend(n[i+512:i+1024])
        spec=abs(np.fft.rfft(train*np.hanning(512),n=16384));grid=np.arange(320,367)
        freq=grid[np.argmax(spec[grid])]/1024
        design=np.column_stack([np.cos(2*np.pi*freq*t),np.sin(2*np.pi*freq*t)])
        coef=np.linalg.lstsq(design[:512],train,rcond=None)[0]
        pred=detrend(design[512:]@coef)
        base=np.sqrt(np.mean(obs**2));err=np.sqrt(np.mean((obs-pred)**2))
        rows.append([p.stem,i/16,1/freq,np.linalg.norm(coef),base,err,1-err/base])
with (out/'半窗周期外推.csv').open('w',encoding='utf-8-sig',newline='') as f:
    w=csv.writer(f);w.writerow(['航次','起始秒','前半拟合周期','前半幅值','后半去趋势RMSE基准','后半周期预测RMSE','相对降幅']);w.writerows(rows)
v=np.array([r[-1] for r in rows]);print(len(v),sum(v>0),np.percentile(v,[10,50,90]),len(set(r[0] for r in rows)))
print(sorted([(round(np.median([r[-1] for r in rows if r[0]==k]),3),k[-4:]) for k in set(r[0] for r in rows)])[:3])
