from pathlib import Path
import csv
import numpy as np
from PIL import Image,ImageDraw,ImageFont
out=Path(__file__).resolve().parent
def read(name):
    with (out/name).open(encoding='utf-8-sig') as f:return list(csv.DictReader(f))
r=next(v for v in read('滞后历史回放.csv') if v['航次'].endswith('0037'))
a=np.loadtxt(out.parents[2]/'data/plane11/whole'/(r['航次']+'.csv'),delimiter=',',skiprows=1,usecols=(1,2,3,4))
h,n,l,right=np.median(a[:len(a)//16*16].reshape(-1,16,4),axis=1).T
t=np.arange(2495,2606);e=(l+right)/2
v=n[t]-n[t-3]; pred=float(r['截距'])+float(r['系数'])*(e[t-2]-e[t-5]); residual=v-pred
cut=float(r['历史绝对残差P99的航次中位数'])
events=[(int(x['起始秒']),int(x['末秒'])) for x in read('滞后残差连续事件.csv') if x['航次']==r['航次'] and int(x['持续秒数'])>=4 and 2495<=int(x['起始秒'])<=2605]
img=Image.new('RGB',(1250,900),'white');d=ImageDraw.Draw(img)
font=lambda size:ImageFont.truetype('C:/Windows/Fonts/msyh.ttc',size)
d.text((65,15),'0037 航次  |  冷却器短时响应复核',font=font(30),fill='#182b41')
d.text((65,62),'每点为 1 秒中位数；浅灰底为持续至少 4 秒的同向超限段。',font=font(18),fill='#364759')
panels=[('气压高度',[(h[t],'#325979')]),('左发 K1（蓝）与右发 K2（橙）',[(l[t],'#22659e'),(right[t],'#c5681a')]),('冷却器转速',[(n[t],'#24776c')]),('3 秒变化残差（红线为历史参考界限）',[(residual,'#483875')])]
X=lambda i:110+(i-t[0])*1090/(t[-1]-t[0])
for j,(label,lines) in enumerate(panels):
    top=135+j*181;bot=top+130
    lo=min(min(s) for s,_ in lines);hi=max(max(s) for s,_ in lines)
    Y=lambda y:bot-5-(y-lo)*(bot-top-10)/(hi-lo)
    d.text((65,top-31),label,font=font(18),fill='#213546')
    for b,c in events:d.rectangle((X(b-.5),top,X(c+.5),bot),fill='#eceff2')
    for z in [lo,hi]:d.text((7,Y(z)-8),f'{z:,.0f}',font=font(15),fill='#3c515e')
    if j==3:
        for z in [-cut,cut]:d.line((110,Y(z),1200,Y(z)),fill='#aa4f47',width=2)
    for s,color in lines:d.line([(X(i),Y(z)) for i,z in zip(t,s)],fill=color,width=3)
for i in range(2500,2601,10):d.text((X(i)-18,823),str(i),font=font(15),fill='#334958')
d.text((530,854),'距航次起点的时间（秒）',font=font(18),fill='#334958')
img.save(out/'0037候选时间轴.png')
assert len(events)==6
for b,c in sorted(events):
    sl=slice(b,c+1); print(b,c,round(e[c]-e[b],1),round(n[c]-n[b]),round(h[c]-h[b]))
