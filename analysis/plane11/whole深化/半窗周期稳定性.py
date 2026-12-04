import csv
from pathlib import Path
import numpy as np
out=Path(__file__).resolve().parent
with (out/'平稳段周期特征.csv').open(encoding='utf-8-sig') as f:windows=list(csv.DictReader(f))
def peak(y):
    t=np.arange(len(y))/16
    clean=y-np.polyval(np.polyfit(t,y,1),t)
    w=np.hanning(len(y))
    spec=np.abs(np.fft.rfft(clean*w,n=8192))
    k=32+np.argmax(spec[32:513])
    return 512/k,2*spec[k]/w.sum()
rows=[]
for p in sorted((out.parents[2]/'data/plane11/whole').glob('*.csv')):
    n=np.loadtxt(p,delimiter=',',skiprows=1,usecols=2)
    for r in windows:
        if r['航次']!=p.stem:continue
        s=int(float(r['起始秒']));y=n[s*16:(s+64)*16];rows.append([p.stem,s,float(r['1至16秒带内最强周期秒']),*peak(y[:512]),*peak(y[512:])])
with (out/'半窗周期稳定性.csv').open('w',encoding='utf-8-sig',newline='') as f:
    w=csv.writer(f);w.writerow(['航次','起始秒','原64秒主周期','前半主周期','前半振幅','后半主周期','后半振幅']);w.writerows(rows)
g=[r for r in rows if 2.8<r[2]<3.2];both=[r for r in g if 2.8<r[3]<3.2 and 2.8<r[5]<3.2]
print(len(g),len(both),len(set(r[0] for r in both)),np.percentile([r[j] for r in both for j in [4,6]],[10,50,90]),np.percentile([max(r[4],r[6])/min(r[4],r[6]) for r in both],[50,90]))
assert len(rows)==216
