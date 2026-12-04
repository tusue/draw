"""生成可离线缩放、回查原始采样点的趋势及案例页。"""
import base64
import csv
import json
from pathlib import Path
import numpy as np

HERE=Path(__file__).resolve().parent
OUT=HERE/"多尺度卡滞实验"
STYLE="""<!doctype html><meta charset=utf-8><style>body{max-width:1200px;margin:32px auto;font:16px system-ui;color:#17343b;padding:0 16px}canvas{width:100%;height:180px;border-bottom:1px solid #cdd}label,select,input,button{margin:4px;padding:4px}h3{margin-bottom:2px}output{display:block;min-height:22px}pre{white-space:pre-wrap}</style>"""
def read(name):
    with (OUT/(name+".csv")).open(encoding="utf-8-sig") as stream:return list(csv.DictReader(stream))


def js(values):
    if isinstance(values,np.ndarray):values=values.tolist()
    if isinstance(values,list):values=[None if isinstance(x,float) and not np.isfinite(x) else x for x in values]
    return json.dumps(values,ensure_ascii=False,allow_nan=False,separators=(",",":"))


PLOT="""
function line(canvas,series,first,last,step,colors,dots){
 const c=canvas.getContext('2d'),W=canvas.width=1100,H=canvas.height=180;
 let lo=Infinity,hi=-Infinity;
 for(const a of series)for(let i=first;i<=last;i++)if(Number.isFinite(a[i])){lo=Math.min(lo,a[i]);hi=Math.max(hi,a[i]);}
 if(!isFinite(lo)){c.fillText('此范围无可用观测',70,75);return;}
 if(hi===lo){hi+=1;lo-=1}
 const X=i=>78+(i-first)*995/Math.max(1,last-first),Y=v=>150-135*(v-lo)/(hi-lo);
 c.font='13px system-ui';c.fillStyle='#42545a';
 for(let k=0;k<4;k++){const v=lo+(hi-lo)*k/3;c.fillText(Number(v.toPrecision(4)),0,Y(v)+4);c.fillStyle='#d9e0e1';c.fillRect(76,Y(v),997,1);c.fillStyle='#42545a'}
 for(let k=0;k<=4;k++){const i=Math.round(first+(last-first)*k/4);c.fillText((i*step+(dots?1:0)).toFixed(dots?0:1),X(i)-10,173)}
 series.forEach((a,j)=>{c.strokeStyle=colors[j];c.lineWidth=1.4;c.beginPath();let prev=false;
 for(let i=first;i<=last;i++){if(!Number.isFinite(a[i])){prev=false;continue}if(prev)c.lineTo(X(i),Y(a[i]));else c.moveTo(X(i),Y(a[i]));prev=true}c.stroke();
 if(dots)for(let i=first;i<=last;i++)if(Number.isFinite(a[i])){c.fillStyle=dots[i];c.beginPath();c.arc(X(i),Y(a[i]),3.7,0,Math.PI*2);c.fill()}})
}
"""
def trends():
    rows=read("逐轮特征"); colors={int(r["轮次"]):("#007978" if r["来源"]=="whole" else "#c04b12") for r in rows}
    data={}
    for r in rows:
        values=data.setdefault(r["特征"],{k:[None]*43 for k in ["P5","中位数","P95","有效窗口数"]})
        for k,v in values.items():v[int(r["轮次"])-1]=float(r[k]) if r[k] else None
    html=STYLE+"<title>逐轮特征</title><h1>43 轮仿真特征</h1><p>绿色 whole · 橙色 broken。16、31 轮已知注入卡滞。横轴为轮次，空缺表示无可用窗口。</p><select id=k></select><select id=q>"+''.join(f"<option>{x}</option>" for x in ["中位数","P5","P95","有效窗口数"])+"</select><canvas id=plot></canvas><output id=info></output><p><a href='案例0016.html'>第 16 轮案例</a>　<a href='案例0031.html'>第 31 轮案例</a></p><script>"+PLOT+"const D="+js(data)+",C="+js([colors[i] for i in range(1,44)])+""";const [k,q,plot,info]=["k","q","plot","info"].map(id=>document.getElementById(id));for(const s of Object.keys(D))k.add(new Option(s,s));k.value='留轮原始残差';
 function draw(){line(plot,[D[k.value][q.value]],0,42,1,['#929fa4'],C)}k.onchange=q.onchange=draw;draw();
 plot.onmousemove=e=>{const i=Math.min(42,Math.max(0,Math.round(((e.offsetX/plot.clientWidth)*1100-78)/995*42)));info.textContent='第 '+(i+1)+' 轮 · '+q.value+' '+(D[k.value][q.value][i]??'无数据')};</script>"""
    (OUT/"趋势图.html").write_text(html,encoding="utf8")


def case(run):
    p=next((HERE.parents[1]/"data/plane11-2").glob(f"*_{run:04}.csv"))
    raw=np.loadtxt(p,delimiter=",",skiprows=1,usecols=(1,2,3,4))
    z=np.load(OUT/f"逐秒_{run:04}.npz"); names=["留轮原始参考","留轮原始残差","历史原始参考","历史原始残差",*[b+"功率" for b in ["慢频","低频","中频","高频"]]]
    data={k:json.loads(js(z[k])) for k in names}; data["stamp"]=z["T"].tolist(); data["rawT"]=np.loadtxt(p,delimiter=",",skiprows=1,usecols=0,dtype="U16").tolist()
    events=[r for r in read("事件") if int(r["轮次"])==run and r["分支"]=="原始"]
    # Full-resolution Welch display shares the valid-window mask with the stored features.
    valid=np.flatnonzero(np.isfinite(z["总功率"]))
    heat=np.zeros((len(z["T"]),256),dtype=np.uint8)
    t=np.arange(1024)-511.5
    hann=np.hanning(512)
    for start in range(0,len(valid),128):
        ix=valid[start:start+128]
        sample=raw[z["原始点"][ix,None]+np.arange(-1024,0),1]
        y=sample-sample.mean(1)[:,None]-(sample@t/(t@t))[:,None]*t
        power=sum(abs(np.fft.rfft(y[:,off:off+512]*hann,axis=1))**2 for off in (0,256,512))/(3*512*(hann@hann))
        power[:,1:-1]*=2
        # -30 to +90 dB relative to one squared signal unit per bin; zero denotes missing.
        heat[ix]=1+np.clip((10*np.log10(np.maximum(power[:,1:],1e-30))+30)*254/120,0,254).astype(np.uint8)
    data["heat"]=base64.b64encode(heat.tobytes()).decode()
    html=STYLE+f"<title>第 {run} 轮卡滞回放</title><h1>第 {run} 轮 · 原始采样与匹配参考</h1><p>{p.name}。横轴为相对秒，参考曲线按窗末对齐。滑动查看原始采样点，选择事件定位提示时刻。</p>"
    html+="<select id=mode><option>留轮</option><option>历史</option></select><select id=event></select><label>起始秒<input type=number id=start value=550></label><label>时长秒<input type=number id=width1 value=600></label><output id=info></output>"
    for i,title in enumerate(["气压高度 H_p","左发 K1（绿）与右发 K2（橙）","冷却器 N_TC（绿）与参考中位数（橙）","实测减参考","Welch 时频图 · 0.03125–8 Hz，深色为高功率（−30 至 90 dB，白色缺测）"]):html+=f"<h3>{title}</h3><canvas id=p{i}></canvas>"
    html+="<p>112 点四通道同步恒值 · "+("第 13,147–13,258 点，09:42:26.750 起" if run==16 else "第 13,169–13,280 点，18:07:00.125 起")+"。注入时刻未知。</p><script>"+PLOT+"const A="+js(raw.T.tolist())+",D="+js(data)+",E="+js(events)+""";
 const [mode,event,start,width1,info,p0,p1,p2,p3,p4]=["mode","event","start","width1","info","p0","p1","p2","p3","p4"].map(id=>document.getElementById(id));const heat=atob(D.heat);const colors=['#007978','#cb5729'];function limits(){let a=Math.max(0,Math.min(A[0].length-2,Math.floor(+start.value*16)||0));return [a,Math.min(A[0].length-1,a+Math.max(16,Math.floor(+width1.value*16)||16))]}
 function render(){const [a,b]=limits();const ref=D[mode.value+'原始参考'],res=D[mode.value+'原始残差'];
 const aligned=x=>new Proxy({}, {get:(o,i)=>x[Math.floor((Number(i)+1)/16)-1]});
 [[p0,[A[0]]],[p1,[A[2],A[3]]],[p2,[A[1],aligned(ref)]],[p3,[aligned(res)]]].forEach(([p,s])=>line(p,s,a,b,1/16,colors));
 const c=p4.getContext('2d');p4.width=1100;p4.height=180;const pix=c.createImageData(995,135),first=Math.floor((a+1)/16)-1,last=Math.floor((b+1)/16)-1;
 for(let col=0;col<995;col++){let sec=Math.round(first+(last-first)*col/994);for(let row=0;row<135;row++){
 const freq=Math.round((134-row)*255/134),val=heat.charCodeAt(sec*256+freq)||0,t=(val-1)/254,i=(row*995+col)*4;
 pix.data[i]=val?235-220*t:255;pix.data[i+1]=val?246-160*t:255;pix.data[i+2]=val?243-135*t:255;pix.data[i+3]=255}}
 c.putImageData(pix,78,10);c.fillStyle='#234';c.fillText('8 Hz',15,17);c.fillText('4 Hz',15,80);c.fillText('0.031 Hz',15,145);
 for(let j=0;j<=4;j++)c.fillText(((a+(b-a)*j/4)/16).toFixed(1),70+995*j/4,170);
 const chosen=E[event.value];if(chosen){const point=Number(chosen.提示点)-1;if(point>=a&&point<=b)for(const canvas of [p0,p1,p2,p3,p4]){let ctx=canvas.getContext('2d');ctx.fillStyle='#963650';ctx.fillRect(78+(point-a)*995/(b-a),8,2,140)}}}
 function opts(){event.replaceChildren(new Option('选择事件',''));for(const [i,r] of E.entries())if(r.模式===mode.value)event.add(new Option(r.提示相对秒+' 秒 · '+r.特征组+' · '+r.触发项,i));render()}
 event.onchange=()=>{const r=E[event.value];if(r){start.value=Math.max(0,Math.floor(+r.提示相对秒)-60);width1.value=120;info.textContent=r.提示T+' · 原始点 '+r.提示点}render()};mode.onchange=opts;start.oninput=width1.oninput=render;opts();
 for(const canvas of [p0,p1,p2,p3])canvas.onmousemove=e=>{const [a,b]=limits();let i=Math.max(a,Math.min(b,Math.round(a+((e.offsetX/canvas.clientWidth)*1100-78)/995*(b-a))));info.textContent='原始点 '+(i+1)+' · '+(i/16).toFixed(3)+' 秒 · N_TC '+A[1][i]+' · T '+D.rawT[i]};
 </script>"""
    (OUT/f"案例{run:04}.html").write_text(html,encoding="utf8")


if __name__=="__main__":
    trends()
    for r in (16,31):case(r)

from collections import defaultdict
from html import escape

def overview():
    rows=read("滤波与特征组对照")
    baseline={}
    with (HERE/"whole参照卡滞回放.csv").open(encoding="utf-8-sig") as f:
        for row in csv.DictReader(f):
            if int(row["轮次"]) in (16,31):baseline[int(row["轮次"])]=int(row["首次提示秒"])
    assert baseline=={16:710,31:830}
    grouped=defaultdict(list)
    for r in rows:
        grouped[r["模式"],r["分支"],r["特征组"]].append(r)
    result=[]
    for (mode,branch,group),items in grouped.items():
        cases={int(r["轮次"]):r for r in items if int(r["轮次"]) in baseline}
        for source in ["whole","broken"]:
            others=[r for r in items if int(r["轮次"]) not in baseline and r["来源"]==source]
            seconds=sum(int(r["可评秒"]) for r in others)
            count=sum(int(r["事件数"]) for r in others)
            row=dict(模式=mode,分支=branch,特征组=group,比较目录=source,总轮数=len(others),可评分轮数=sum(int(r["可评秒"])>0 for r in others),触发轮数=sum(int(r["事件数"])>0 for r in others),可评小时=round(seconds/3600,3),事件数=count,每小时候选=round(count*3600/seconds,3) if seconds else "")
            for j in baseline:
                first=cases[j]["首次提示秒"];row[f"{j}首次秒"]=first;row[f"{j}相对旧基线秒"]=round(float(first)-baseline[j],3) if first else ""
                row[f"{j}表现前120秒首提示"]=cases[j]["表现前120秒首提示"]
            result.append(row)
    with (OUT/"滤波分组汇总.csv").open("w",encoding="utf-8-sig",newline="") as f:
        w=csv.DictWriter(f,fieldnames=result[0]);w.writeheader();w.writerows(result)
    table=[]
    for r in result:
        if r["模式"]=="历史" and r["比较目录"]=="whole":
            table.append('<tr>'+''.join('<td>'+escape(str(r[k]) or '—')+'</td>' for k in ["分支","特征组","16首次秒","31首次秒","可评分轮数","触发轮数","每小时候选"])+'</tr>')
    html=STYLE+"""<title>冷却器卡滞实验结果</title><style>table{border-collapse:collapse}td,th{padding:6px 12px;text-align:right;border-bottom:1px solid #ccd}</style><h1>涡轮冷却器卡滞 · 实验结果</h1><p><a href="趋势图.html">43 轮特征趋势</a>　<a href="案例0016.html">第 16 轮回放</a>　<a href="案例0031.html">第 31 轮回放</a>　<a href="滤波分组汇总.csv">滤波对照表</a></p>
<h2>按历史轮次回放</h2><p>首次提示为距文件起点的秒数。右三列汇总 17 个 whole 参考文件的评分覆盖和候选事件。第 16、31 轮已知注入，注入时刻未知。各组可评时间随预热、工况匹配及历史标定而异。</p>
<table><tr><th>分支</th><th>特征组</th><th>16 轮首次提示</th><th>31 轮首次提示</th><th>可评分轮数</th><th>触发轮数</th><th>每可评小时候选</th></tr>"""+''.join(table)+"""</table>
<h2>判据和时间口径</h2><p>旧基线每 10 秒评一次，连续 3 窗确认。逐秒版本使用最近 10 秒的中位数，连续 30 个窗末满足低于参考值 10% 后确认。窗末使用最后一个采样的时间戳。三种滤波只改变 N_TC，工况匹配共用原始高度与发动机读数。</p><p>匹配使用高度每 1000、左右发各每 5 分箱，10 秒内首末一秒高度中位数之差以 ±50 分为三类。参考轮需有至少三个非重叠窗口，匹配至少三轮。参考中位和下界分别汇总各轮的中位数和 P10。</p>
<p>残差和响应增益检查下侧 1%，冻结检查上侧 1%，四频带占比及谱熵检查双侧各 0.5%。标定按航次等权，至少三轮。冻结及频域在有效原始窗口评分，动态增益仅在 30 秒内平均发动机升幅 ≥5 时评分，残差检测仅在匹配参考 ≥10000 时评分。单组连续越界合并为事件。首次越界可能来自其他飞行阶段。</p>
<p>升速回放采用 30 秒窗，首尾各 5 秒双发平均转速极差 ≤2、两端增幅 ≥5、参考冷却器增幅 ≥1000。发动机高于起始平台 1 个单位为响应计时起点，保留右删失事件。事件判定在完整观察窗结束后可用。</p>
<p>逐秒 NPZ 文件以列名读取。原始点编号从 1 开始，T 为 CSV 时间戳；缺测以 NaN 表示。逐轮表提供有效窗口数、中位、P5、P95。严格恒值与频谱使用原始采样；四频带时频图显示对数功率。实验运行于本地。</p>"""
    (OUT/"实验结果.html").write_text(html,encoding="utf8")

if __name__=="__main__":overview()
def details():
    from itertools import groupby
    thresholds=read("分位阈值")
    with (OUT/"逐特征越界.csv").open("w",encoding="utf-8-sig",newline="") as f:
        w=csv.writer(f);w.writerow(["轮次","模式","分支","触发项","首次越界点","首次越界T","末点","末点T","持续秒"])
        for run,items in groupby(thresholds,key=lambda r:r["轮次"]):
            with np.load(OUT/f"逐秒_{int(run):04}.npz") as z:
                points=z["原始点"];stamps=z["T"]
                for row in items:
                    s=row["分支"];mode=row["模式"];name=row["指标"];prefix=mode+s
                    low=float(row["下分位"]);hi=float(row["上分位"])
                    if name=="残差":mask=(z[prefix+"参考"]>=10000)&(z[prefix+"残差"]<low)
                    elif name=="响应增益":mask=z[s+name]<low
                    elif name=="恒值秒":mask=z[name]>hi
                    else:
                        a=z[name];mask=(a<low)|(a>hi)
                    change=np.diff(np.r_[False,mask,False].astype(int))
                    for i,j in zip(np.flatnonzero(change==1),np.flatnonzero(change==-1)):
                        w.writerow([run,mode,s,name,points[i],stamps[i],points[j-1],stamps[j-1],j-i])
    with (OUT/"覆盖明细.csv").open("w",encoding="utf-8-sig",newline="") as f:
        w=csv.writer(f);w.writerow(["轮次","模式","总秒窗","未满10秒或窗内无效","相近工况不足三参考轮","参考转速低于10000","固定判据可评秒"])
        for path in sorted(OUT.glob("逐秒_*.npz")):
            with np.load(path) as z:
                valid=np.isfinite(z["原始水平"])
                for mode in ["留轮","历史"]:
                    ref=z[mode+"原始参考"];scored=ref>=10000
                    counts=[sum(~valid),sum(valid&~np.isfinite(ref)),sum(ref<10000),sum(scored)]
                    assert sum(counts)==len(ref)
                    w.writerow([path.stem[-4:],mode,len(ref),*counts])

if __name__=="__main__":details()
