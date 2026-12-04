import csv
from pathlib import Path
import numpy as np
out=Path(__file__).resolve().parent
with (out.parent/'10秒窗口特征.csv').open(encoding='utf-8-sig') as f:rows=list(csv.DictReader(f))
groups={}
for name in sorted(set(r['文件'] for r in rows)):
    groups[name[-4:]]=np.array([[float(v[k]) for k in ['相对起始秒','高度中位数','K1中位数','K2中位数','转速中位数']] for v in rows if v['文件']==name])
a=groups['0005'];result=[]
for length in [12,24,42,84]:
    for start in range(2400,3240-length*10+1,length*10):
        target=a[(a[:,0]>=start)&(a[:,0]<start+length*10)]
        assert len(target)==length
        for name,b in groups.items():
            if name=='0005':continue
            idx=np.arange(len(b)-length+1)[:,None]+np.arange(length)
            seq=b[idx];dist=(seq[:,:,1:4]-target[:,1:4])/[300,3,3]
            ok=(seq[:,-1,0]-seq[:,0,0]==10*(length-1))&(abs(dist)<=1).all((1,2))&(seq[:,:,1:4]>=[3000,70,70]).all((1,2))
            if ok.any():
                s=seq[ok][np.argmin((dist[ok]**2).mean((1,2)))]; diff=target[:,4]-s[:,4]
                result.append([start,length*10,name,int(s[0,0]),np.median(diff),diff.max(),np.sum(diff<0)])
with (out/'0005固定航次轨迹.csv').open('w',encoding='utf-8-sig',newline='') as f:
    w=csv.writer(f);w.writerow(['目标起始秒','时长秒','参照航次','参照起始秒','偏差中位数','最大有符号偏差','偏低窗数']);w.writerows(result)
for length in [120,240,420,840]:
    g=[r for r in result if r[1]==length];print(length,[(t,[v[2] for v in g if v[0]==t]) for t in sorted(set(v[0] for v in g))])
g=[r for r in result if r[1]==120];print('negative',sum(r[5]<0 for r in g),len(g))
