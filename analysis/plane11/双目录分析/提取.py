import csv
from pathlib import Path
import numpy as np
out = Path(__file__).resolve().parent
root = out.parents[2]/'data/plane11'
runs, windows, conditions = [], [], []
def write(name, rows):
    with (out/name).open('w',newline='',encoding='utf-8-sig') as f:
        w=csv.DictWriter(f,fieldnames=rows[0]); w.writeheader(); w.writerows(rows)
for p in sorted(root.glob('*/*.csv')):
    a=np.loadtxt(p,delimiter=',',skiprows=1,usecols=(1,2,3,4),ndmin=2)
    with p.open(encoding='utf-8-sig') as f:
        t=np.array([sum(float(x)*s for x,s in zip(r['T'].split(':'),(3600,60,1))) for r in csv.DictReader(f)])
    dt=np.diff(t); dt[dt < -43200]+=86400
    t=np.r_[0,np.cumsum(dt)]
    valid=np.isfinite(a).all(1)&(a!=0).any(1)
    h,n,l,r=a[valid].T
    key={'目录':p.parent.name,'文件':p.stem}
    row=dict(key,点数=len(t),有效点数=int(valid.sum()),时长秒=round(t[-1],3),间隔异常数=int(((dt<.0619)|(dt>.0631)).sum()))
    for label,x in zip(('高度','转速','左发','右发'),(h,n,l,r)):
        for k,v in zip(('均值','标准差','最小','P10','中位数','P90','最大'),[x.mean(),x.std(),*np.percentile(x,[0,10,50,90,100])]):
            row[label+k]=round(v,3)
    row['左右差绝对值P95']=np.percentile(abs(l-r),95)
    runs.append(row)
    for label,mask in [('双发低于3',(l<3)&(r<3)),('双发80至90高度5000至7000',(l>=80)&(l<90)&(r>=80)&(r<90)&(h>=5000)&(h<7000))]:
        x=n[mask]
        conditions.append(dict(key,工况=label,点数=len(x),转速中位数=np.median(x) if len(x) else '',高于60000比例=(x>60000).mean() if len(x) else ''))
    for i in range(0,len(a)-159,160):
        if not valid[i:i+160].all() or np.any(abs(dt[i:i+159]-.0625)>.001): continue
        b=a[i:i+160]; x=b[:,1]; m=np.median(b,axis=0)
        windows.append(dict(key,起始秒=round(t[i],3),高度=m[0],左发=m[2],右发=m[3],转速中位数=m[1],转速四分位距=np.ptp(np.percentile(x,[25,75])),标准差=round(x.std(),3),斜率每秒=round((np.median(x[-16:])-np.median(x[:16]))/9,3)))
write('逐文件.csv',runs); write('工况.csv',conditions); write('窗口.csv',windows)
