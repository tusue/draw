import csv
from pathlib import Path
import numpy as np
out=Path(__file__).resolve().parent
p=next((out.parents[2]/'data/plane11/whole').glob('*0035.csv'))
a=np.loadtxt(p,delimiter=',',skiprows=1,usecols=(1,2,3,4))
rows=[]
for seconds in (64,128,256):
    start=4576-seconds//2
    b=a[start*16:(start+seconds)*16];h,n,l,r=b.T
    t=np.arange(len(n))/16
    y=n-np.polyval(np.polyfit(t,n,1),t)
    power=abs(np.fft.rfft(y*np.hanning(len(y))))**2
    bins=np.arange(2,seconds+1)
    k=bins[np.argmax(power[bins])]
    rows.append([start,seconds,seconds/k,power[k]/power[bins].sum(),np.ptp(h),np.ptp(l),np.ptp(r),n.min(),n.max()])
with (out/'0035多窗长频谱.csv').open('w',encoding='utf-8-sig',newline='') as f:
    w=csv.writer(f);w.writerow(['起始秒','窗长秒','最强周期秒','最强点功率占比','高度极差','左发极差','右发极差','转速最小','转速最大']);w.writerows(rows)
for row in rows:print(np.round(row,2))
s=np.median(a[4544*16:4608*16,1].reshape(-1,16),axis=1)
print('per4s',np.round(s[::4]),'trough',4544+np.argmin(s))
