import csv
from pathlib import Path
import numpy as np
out=Path(__file__).resolve().parent
rows=[]
for p in sorted((out.parents[2]/'data/plane11/whole').glob('*.csv')):
    a=np.loadtxt(p,delimiter=',',skiprows=1,usecols=(1,2,3,4))
    for i in range(0,len(a)-1023,1024):
        b=a[i:i+1024];h,n,l,r=b.T
        if h.min()<3000 or min(l.min(),r.min())<70 or np.ptp(h)>200 or max(np.ptp(l),np.ptp(r))>3:continue
        t=np.arange(1024)/16
        y=n-np.polyval(np.polyfit(t,n,1),t)
        power=abs(np.fft.rfft(y*np.hanning(len(y))))**2
        band=power[4:65]
        if band.sum()==0:continue
        k=band.argmax()+4
        rows.append([p.stem,i/16,64/k,band.max()/band.sum(),np.std(y)])
with (out/'平稳段周期特征.csv').open('w',encoding='utf-8-sig',newline='') as f:
    w=csv.writer(f);w.writerow(['航次','起始秒','1至16秒带内最强周期秒','单频点带内功率占比','去趋势转速标准差']);w.writerows(rows)
print(len(rows),len(set(r[0] for r in rows)))
from collections import Counter
print(Counter(round(r[2],2) for r in rows).most_common(8))
print(sorted(rows,key=lambda r:r[3],reverse=True)[:3])
