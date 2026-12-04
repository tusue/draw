import csv
from pathlib import Path
import numpy as np
out=Path(__file__).resolve().parent
with (out.parent/'10秒窗口特征.csv').open(encoding='utf-8-sig') as f:
    rows=list(csv.DictReader(f))
def column(k):return np.array([float(r[k]) for r in rows])
names=np.array([r['文件'] for r in rows])
h,l,r,n,t=map(column,['高度中位数','K1中位数','K2中位数','转速中位数','相对起始秒'])
dh=np.r_[np.nan,np.diff(h)]
ok=(h>=5000)&(h<7000)&(l>=80)&(l<90)&(r>=80)&(r<90)&(np.r_[False,names[1:]==names[:-1]])&(np.r_[0,np.diff(t)]==10)
outrows=[]
for i in np.where(ok)[0]:
    diff=np.column_stack(((h-h[i])/300,(l-l[i])/3,(r-r[i])/3,(dh-dh[i])/100))
    idx=np.where(ok&(names!=names[i])&(abs(diff)<=1).all(1))[0]
    votes=[]
    for peer in np.unique(names[idx]):
        j=idx[names[idx]==peer];votes.append(n[j[np.argmin((diff[j]**2).sum(1))]])
    outrows.append([names[i],t[i],n[i],len(votes),round(n[i]-np.median(votes),1) if len(votes)>=5 else ''])
with (out/'高空匹配窗口.csv').open('w',encoding='utf-8-sig',newline='') as f:
    w=csv.writer(f);w.writerow(['航次','起始秒','转速','参照航次数','相对参照偏差']);w.writerows(outrows)
for name in np.unique(names):
    a=[v[-1] for v in outrows if v[0]==name and v[-1]!='']
    if a: print(name[-4:],len(a),np.median(a))
print('coverage',sum(v[-1]!='' for v in outrows),len(outrows))
