"""本机运行 python analysis/plane11-2/多尺度实验.py。所有时刻均为窗末可用时刻。"""
import csv

import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
OUT = HERE / "多尺度卡滞实验"
OUT.mkdir(exist_ok=True)
sys.path.insert(0, str(HERE.parent / "plane11"))
from 轮次趋势 import chart

BRANCH = ["原始", "中值", "低通"]
CHANNEL = ["H_p","N_TC","K1","K2"]
CASES = {16:680,31:800}
BANDS = ["慢频","低频","中频","高频"]
FILTER = 1-np.exp(-2*np.pi/16)


def save(name, rows):
    with (OUT/name).open("w",encoding="utf-8-sig",newline="") as f:
        w=csv.DictWriter(f,fieldnames=rows[0])
        w.writeheader()
        w.writerows(rows)


def spans(mask):
    d=np.diff(np.r_[False,mask,False].astype(int))
    return list(zip(np.flatnonzero(d==1),np.flatnonzero(d==-1)))


def filters(x):
    med=np.median(np.lib.stride_tricks.sliding_window_view(np.pad(x,(4,0),mode="edge"),5),axis=1)
    lp=np.empty_like(x)
    lp[0]=x[0]
    for i in range(1,len(x)):
        lp[i]=lp[i-1]+FILTER*(x[i]-lp[i-1])
    return np.column_stack([x,med,lp])


def correlations(u,v):
    u=u-u.mean(1)[:,None]
    v=v-v.mean(1)[:,None]
    den=np.sqrt((u*u).sum(1)*(v*v).sum(1))
    return np.divide((u*v).sum(1),den,out=np.full(len(u),np.nan),where=den>1e-9)


def extract(path,step):
    a=np.genfromtxt(path,delimiter=",",skip_header=1,usecols=(1,2,3,4))
    stamp=np.loadtxt(path,delimiter=",",skiprows=1,usecols=0,dtype="U16")
    ms=np.char.add("2000-01-01T",stamp).astype("datetime64[ms]").astype("int64")
    dt=np.diff(ms)
    clean=np.isfinite(a).all(1)&(a!=0).any(1)
    cuts=np.unique(np.r_[0,len(a),np.flatnonzero(~np.isin(dt,[62,63]))+1,np.flatnonzero(np.diff(clean.astype(int)))+1])
    ends=np.arange(16,len(a)+1,16)
    size=len(ends)
    f=defaultdict(lambda:np.full(size,np.nan))
    keys=[None]*size
    lookup=defaultdict(list)
    freeze=[]
    for lo,hi in zip(cuts[:-1],cuts[1:]):
        if not clean[lo]:continue
        raw=a[lo:hi]; n=raw[:,1]; filt=filters(n)
        changes=np.r_[0,np.where(np.diff(n)!=0)[0]+1,len(n)]
        for l,r in zip(changes[:-1],changes[1:]):
            if r-l>=100:
                freeze.append(dict(起点=lo+l+1,终点=lo+r,T=stamp[lo+l],转速=n[l],同步恒值通道=",".join(np.array(CHANNEL)[np.ptp(raw[l:r],axis=0)==0]),前跳=n[l]-n[l-1] if l else "",后跳=n[r]-n[r-1] if r<len(n) else ""))
        for seconds in [1,2,10,30,64]:
            length=seconds*16
            valid=np.flatnonzero((ends>=lo+length)&(ends<=hi))
            for start in range(0,len(valid),256):
                ix=valid[start:start+256]
                idx=ends[ix,None]-lo+np.arange(-length,0)
                b=raw[idx]; v=b[:,:,1]
                def put(k,x): f[k][ix]=x
                if seconds==1:
                    for j,s in enumerate(BRANCH):put(s+"秒水平",np.median(filt[idx,j],axis=1))
                    for j,c in enumerate(CHANNEL):put(c+"秒中位",np.median(b[:,:,j],1))
                if seconds==2:
                    diff=np.diff(v,axis=1)
                    put("相等比例",(diff==0).mean(1))
                    for j,c in enumerate(CHANNEL):put(c+"全窗冻结",np.ptp(b[:,:,j],axis=1)==0)
                    # Parallel sliding left boundary per window.
                    for tol,key in [(0,"恒值秒"),(2*step,"近恒值秒")]:
                        best=np.ones(len(v),int)
                        for t in range(1,32):
                            outside=(np.maximum.accumulate(v[:,t::-1],axis=1)-np.minimum.accumulate(v[:,t::-1],axis=1))>tol
                            lengths=np.where(outside.any(1),outside.argmax(1),t+1)
                            best=np.maximum(best,lengths)
                        put(key,best/16)
                    for j,s in enumerate(BRANCH):
                        x=filt[idx,j]; d=np.diff(x,axis=1)*16
                        put(s+"斜率",(x[:,-1]-x[:,0])*16/31)
                        put(s+"最大升速率",d.max(1));put(s+"最大降速率",d.min(1))
                if seconds==10:
                    t=np.arange(length)-(length-1)/2
                    q=np.percentile(b,[5,25,50,75,95],axis=1)
                    for j,c in enumerate(CHANNEL):
                        x=b[:,:,j]; med=q[2,:,j]
                        detr=x-med[:,None]-(x@t/(t@t))[:,None]*t
                        for k,y in zip(["中位","P5","P95","IQR","MAD","RMS","去趋势标准差"],[med,q[0,:,j],q[4,:,j],q[3,:,j]-q[1,:,j],np.median(abs(x-med[:,None]),1),np.sqrt((x*x).mean(1)),detr.std(1)]):put(c+k,y)
                    h,nm,l,r=q[2].T
                    dh=np.median(b[:,-16:,0],1)-np.median(b[:,:16,0],1)
                    put("高度变化率",dh/9);put("双发平均",(l+r)/2);put("双发差",l-r)
                    vals=np.median(filt[idx],axis=1)
                    for j,s in enumerate(BRANCH):put(s+"水平",vals[:,j])
                    for p,k,val in zip(ix,zip(h//1000,l//5,r//5,np.sign(dh)*(abs(dh)>50)),vals):
                        keys[p]=k
                        if (p+1)%10==0:lookup[k].append(val)
                if seconds==30:
                    e=np.median(b.reshape(-1,30,16,4),axis=2)[:,:,2:].mean(2)
                    gain=e[:,-5:].mean(1)-e[:,:5].mean(1)
                    put("发动机升幅",gain)
                    for j,s in enumerate(BRANCH):
                        speed=np.median(filt[idx,j].reshape(-1,30,16),axis=2)
                        change=speed[:,-5:].mean(1)-speed[:,:5].mean(1)
                        put(s+"转速增幅",change);put(s+"响应增益",np.where(gain>=5,change/np.where(gain>=5,gain,1),np.nan))
                        for k in range(11):
                            u=np.diff(e,axis=1)[:,:29-k]; v1=np.diff(speed,axis=1)[:,k:]
                            corr=correlations(u,v1)
                            if k==0:best=np.full(len(ix),-np.inf); lag=np.full(len(ix),np.nan)
                            better=(corr>best)&(np.ptp(e,axis=1)>=5)
                            best[better]=corr[better];lag[better]=k
                        put(s+"最大相关",np.where(np.isfinite(best),best,np.nan));put(s+"滞后秒",lag)
                if seconds==64:
                    t=np.arange(length)-(length-1)/2
                    y=v-v.mean(1)[:,None]-(v@t/(t@t))[:,None]*t
                    win=np.hanning(512)
                    spec=sum(abs(np.fft.rfft(y[:,o:o+512]*win,axis=1))**2 for o in [0,256,512])/(3*512*(win@win))
                    spec[:,1:-1]*=2
                    power=spec[:,1:];total=power.sum(1);den=np.where(total>0,total,np.nan)
                    put("总功率",total)
                    for label,i,j in zip(BANDS,[1,8,32,128],[8,32,128,257]):
                        bp=spec[:,i:j].sum(1);put(label+"功率",bp);put(label+"占比",bp/den)
                    prob=power/den[:,None]
                    put("主峰Hz",np.where(total>0,(power.argmax(1)+1)/32,np.nan))
                    put("峰占比",power.max(1)/den)
                    put("谱熵",-(prob*np.log(np.maximum(prob,1e-300))).sum(1)/np.log(256))
    stats={k:np.percentile(v,[10,50],axis=0) for k,v in lookup.items() if len(v)>=3}
    qa=dict(原始点=len(a),非有限点=sum(~np.isfinite(a).all(1)),全零点=sum((a==0).all(1)),重复时间=sum(dt==0),倒序=sum(dt<0),其他间隔=sum((dt>0)&~np.isin(dt,[62,63])),有效秒=sum(clean)/16)
    return dict(f=f,keys=keys,ref=stats,qa=qa,stamp=stamp[ends-1],point=ends,time=(ms[ends-1]-ms[0])/1000,freeze=freeze)

def reference(run,pool):
    groups=defaultdict(list)
    for j in pool:
        for k,v in runs[j]["ref"].items():groups[k].append(v)
    levels={k:np.median(v,axis=0) for k,v in groups.items() if len(v)>=3}
    empty=np.full((2,3),np.nan)
    return np.array([levels.get(k,empty) for k in runs[run]["keys"]])


def group_features(f,j,levels):
    s=BRANCH[j]; x=f[s+"水平"]; ref=levels[:,1,j]; eligible=ref>=10000
    return {"残差":np.where(eligible,x-ref,np.nan),"响应增益":f[s+"响应增益"],
            "恒值秒":f["恒值秒"],**{k:f[k] for k in [b+"占比" for b in BANDS]+["谱熵"]}}


def csvwindows(name,cols):
    # Machine-readable compressed arrays preserve precision and missing values.
    np.savez_compressed(OUT/name,**cols)


def initialize():
    global runs,whole
    src=ROOT/"data/plane11-2"
    whole={int(p.stem[-4:]) for p in (ROOT/"data/plane11/whole").glob("*.csv")}
    files=sorted(src.glob("*.csv")); refs=whole-CASES.keys()
    steps=[]
    for p in files:
        if int(p.stem[-4:]) in refs:
            u=np.unique(np.loadtxt(p,delimiter=",",skiprows=1,usecols=2));steps.append(np.diff(u).min())
    assert set(steps)=={1},steps
    runs={int(p.stem[-4:]):extract(p,1) for p in files}
    all_features=set().union(*(r["f"].keys() for r in runs.values()))
    for r in runs.values():
        for k in sorted(all_features-r["f"].keys()):
            r["f"][k]=np.full(len(r["point"]),np.nan)
    print("extracted",len(runs),flush=True)


def experiment():
    qas=[]; frozen=[]; compare=[]; events=[]; thresholds=[]; summaries=[]; response=[]; cases={}
    for run,R in runs.items():
        f=R["f"]; size=len(R["point"]); filegroup="whole" if run in whole else "broken"
        qas.append(dict(轮次=run,来源=filegroup,**R["qa"]))
        frozen.extend(dict(轮次=run,**v) for v in R["freeze"])
        cols=dict(原始点=R["point"],T=R["stamp"],相对秒=R["time"],**f)
        for mode in ["留轮","历史"]:
            pool=sorted(whole-CASES.keys()-{run})
            if mode=="历史":pool=[j for j in pool if j<run]
            levels=reference(run,pool)
            # Nested calibration excludes both the evaluated run and the calibration run.
            # Chronological calibration rows use only their own earlier references.
            cal={j:reference(j,[k for k in pool if k!=j and (mode=="留轮" or k<j)]) for j in pool}
            for branch,s in enumerate(BRANCH):
                ref=levels[:,1,branch];lo=levels[:,0,branch]; x=f[s+"水平"]
                gs=group_features(f,branch,levels)
                calibrators=[group_features(runs[j]["f"],branch,cal[j]) for j in pool]
                prefix=mode+s
                def keep(k,v):cols[prefix+k]=v
                keep("参考",ref);keep("下界",lo);keep("残差",x-ref)
                ratio=x/np.where(ref>=10000,ref,np.nan);keep("比值",ratio)
                below=x<lo; duration=np.full(size,np.nan); integral=duration.copy()
                duration[np.isfinite(ref)]=0;integral[np.isfinite(ref)]=0
                for a,b in spans(below):
                    duration[a:b]=np.arange(1,b-a+1);integral[a:b]=np.cumsum(lo[a:b]-x[a:b])
                keep("偏低持续秒",duration);keep("累计亏损",integral)
                masks=defaultdict(dict); evaluable=defaultdict(list)
                for key,v in gs.items():
                    g=("频域" if key in [b+"占比" for b in BANDS]+["谱熵"] else key)
                    if branch and g in ("频域","恒值秒"):continue
                    training=[c[key][np.isfinite(c[key])] for c in calibrators]
                    training=[a for a in training if len(a)]
                    if len(training)<3:
                        masks[g][key]=np.zeros(size,bool);evaluable[g].append(np.zeros(size,bool));continue
                    # Equal flight weight via a common quantile grid for each calibration flight.
                    dist=np.concatenate([np.quantile(a,np.linspace(0,1,1001)) for a in training])
                    lower,upper=np.quantile(dist,[.005,.995] if g=="频域" else [.01,.99])
                    hit=(v<lower) if key in ("响应增益","残差") else (v>upper)
                    if g=="频域":hit|=v<lower
                    thresholds.append(dict(轮次=run,模式=mode,分支=s,指标=key,下分位=lower,上分位=upper,标定轮数=len(training)))
                    masks[g][key]=hit;evaluable[g].append(np.isfinite(v))
                # Fixed detector on identical raw-engine conditions across filters.
                masks["固定规则"]={"比值低于0.1":ratio<.1};evaluable["固定规则"]=[np.isfinite(ratio)]
                for g,flags in masks.items():
                    mask=np.any(list(flags.values()),axis=0); good=np.any(evaluable[g],axis=0)
                    persist=30 if g=="固定规则" else 1
                    segments=[(a,b) for a,b in spans(mask) if b-a>=persist]
                    for a,b in segments:
                        i=a+persist-1
                        events.append(dict(轮次=run,模式=mode,分支=s,特征组=g,开始点=R["point"][a],结束点=R["point"][b-1],提示点=R["point"][i],提示T=R["stamp"][i],提示相对秒=R["time"][i],持续秒=b-a,触发项="、".join(k for k,m in flags.items() if m[a:b].any())))
                    first=segments[0][0]+persist-1 if segments else None
                    pre=[R["time"][a+persist-1] for a,b in segments if run in CASES and CASES[run]-120<=R["time"][a+persist-1]<CASES[run]]
                    compare.append(dict(轮次=run,来源=filegroup,模式=mode,分支=s,特征组=g,可评秒=int(sum(good)),无覆盖比例=1-good.mean(),事件数=len(segments),每可评小时事件数=len(segments)*3600/sum(good) if good.any() else "",最长持续秒=max((b-a for a,b in segments),default=0),首次提示秒=R["time"][first] if first is not None else "",表现前120秒首提示=pre[0] if pre else ""))
                    if g=="固定规则":
                        confirmed=np.zeros(size,bool)
                        for a,b in segments:
                            confirmed[a+persist-1:b]=True
                        keep("提示",confirmed)
                # 30 s rise with two stable 5 s engine platforms. Record right censoring.
                eng=(f["K1秒中位"]+f["K2秒中位"])/2
                speed=f[s+"秒水平"]
                idx=np.flatnonzero(f["发动机升幅"]>=5); last=-1
                for end in idx:
                    a=end-29
                    if a<last or np.ptp(eng[a:a+5])>2 or np.ptp(eng[end-4:end+1])>2:continue
                    startref=ref[a:a+5];endref=ref[end-4:end+1]
                    if not (np.isfinite(startref).all() and np.isfinite(endref).all()):continue
                    expected=np.median(endref)-np.median(startref)
                    if expected<1000:continue
                    input_start=np.flatnonzero(eng[a:end+1]>=np.median(eng[a:a+5])+1)
                    if not len(input_start):continue
                    i=a+input_start[0]; base=np.median(speed[a:a+5]); hit=np.flatnonzero(speed[i:end+1]>=base+.5*expected)
                    response.append(dict(轮次=run,模式=mode,分支=s,可用点=R["point"][end],可用T=R["stamp"][end],起始点=R["point"][i],起始T=R["stamp"][i],观察秒=end-i,参考增幅=expected,达到50秒=int(hit[0]) if len(hit) else "",结果="达到" if len(hit) else "未达到"))
                    last=end+1
        csvwindows(f"逐秒_{run:04}.npz",cols)
        for k,v in cols.items():
            if k in ("T","相对秒","原始点"):continue
            val=v[np.isfinite(v)].astype(float)
            q=np.percentile(val,[5,50,95]) if len(val) else [""]*3
            summaries.append(dict(轮次=run,来源=filegroup,特征=k,有效窗口数=len(val),P5=q[0],中位数=q[1],P95=q[2]))
        if run in CASES:cases[run]=cols
    for name,rows in [("质量",qas),("原始恒值",frozen),("滤波与特征组对照",compare),("事件",events),("分位阈值",thresholds),("逐轮特征",summaries),("升速事件",response)]:
        save(name+".csv",rows)
    return summaries,cases,events


def synthetic():
    rows=[]
    for name in ["阶跃","尖峰","恒值"]:
        x=np.zeros(320);x[80:]=100
        if name=="尖峰":x[81:]=0
        if name=="恒值":
            x=np.arange(320,dtype=float);x[80:192]=80
        y=filters(x)
        for j,s in enumerate(BRANCH):
            hit=np.flatnonzero(y[80:,j]>=50)
            rows.append(dict(输入=name,分支=s,半幅延迟秒=hit[0]/16 if name=="阶跃" and len(hit) else "",尖峰输出峰值=y[:,j].max() if name=="尖峰" else "",恒值段最大偏差=np.max(abs(y[80:192,j]-80)) if name=="恒值" else ""))
        assert np.allclose(y[:80],filters(x[:80]))
    save("合成信号校验.csv",rows)


if __name__=="__main__":
    synthetic()
    initialize()
    experiment()
    import runpy
    runpy.run_path(str(HERE/"多尺度图表.py"),run_name="__main__")


