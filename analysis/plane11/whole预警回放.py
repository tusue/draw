"""Run the whole-only development replay. All inputs and outputs stay local."""
import argparse
import gzip
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'draw'))
from backend.server import estimate_sample_rate
from backend.conditions import classify as classify_plot
from backend.monitor_conditions import (PHASES, SELECTED_PHASES, SEQUENCE, JOINT_STOP, START, STOP,
                                        TARGETS, selected_seconds, classify_seconds, seconds, spans)
from backend.monitor import CHANNELS, OUTPUT, SELECTED_OUTPUT, phase_signature, calibrate, detect, estimates, fit_reference, flight_reference, combine_references, MIN_REFS

SOURCE = ROOT / 'data/plane11/whole'
METHODS = {True: '分工况', False: '全程统一'}
EVENT_COLUMNS = ['run','method','channel','phase','side','kind','sign','start','first','end','row',
                 'actual','low','high','center','refs','delay','closure','recovered','strength','duration_limit','injection_delay','failure_lead']
BUDGET = 1.0  # candidate events per evaluable flight hour on calibration flights


def read_manifest(paths, path, pooled=False):
    ids = [int(f.stem[-4:]) for f in paths]
    # Known injections are never eligible to build references or tune thresholds.
    role = ['参照' if i in (1,2,4,5) else '校准' if i in (7,9) else '回放' for i in ids]
    meta = pd.DataFrame({'run':ids, 'role':role, 'trajectory':[f.stem for f in paths]}).set_index('run')
    if not path:
        meta['device'] = 'plane11'
        meta['epoch'] = np.where(meta.index <= 31, '初始段', '可能重置，待核实')
        meta['order'] = np.arange(1, len(meta)+1)
    if pooled:
        if len(ids) <= MIN_REFS:
            raise ValueError('逐轮对照至少需要四个航次')
        meta['role'] = '回放'
        return meta
    if path:
        custom = pd.read_csv(path).set_index('run').reindex(ids)
        for key in ('trajectory','role'):
            if key not in custom or custom[key].isna().any():
                raise ValueError('清单必须覆盖所有 whole 航次，含 trajectory、role')
        meta = custom
    if not meta.role.isin(['参照','校准','回放']).all() or not (meta.loc[meta.index.isin((16,31))].role == '回放').all():
        raise ValueError('分组或已知注入航次角色无效')
    if meta.groupby('trajectory').role.nunique().max() != 1:
        raise ValueError('同一基础轨迹跨越了参照、校准或回放组')
    if not meta.role.map({'参照':0,'校准':1,'回放':2}).is_monotonic_increasing:
        raise ValueError('参照和校准必须早于回放')
    if meta[meta.role == '参照'].trajectory.nunique() < 3 or not (meta.role == '校准').any():
        raise ValueError('需要至少三个参照轨迹以及独立校准航次')
    if any(k in meta for k in ('device','epoch','order')):
        if not all(k in meta for k in ('device','epoch','order')):
            raise ValueError('设备趋势需要同时提供 device、epoch、order')
        meta['order'] = pd.to_numeric(meta['order'],errors='raise')
        for _, part in meta.dropna(subset=['device','epoch','order']).groupby(['device','epoch']):
            if part.order.duplicated().any() or not part.order.is_monotonic_increasing:
                raise ValueError('设备运行顺序与文件日期不一致或重复')
    return meta


def evaluate(data, estimates_by_channel, limits, grouped, scale):
    events, masks, delays = [], {}, {}
    for channel, est in estimates_by_channel.items():
        ev, ok, flagged, delay = detect(data, est, channel, limits, grouped, scale)
        for e in ev:
            e['strength'] = round(max(abs(est.score.loc[e['first']]), (e['delay'] or 0) /
                          max(1, limits[(e['phase'] if grouped else '*',channel)][1] or 1)),4)
        masks[channel] = (ok, flagged)
        delays[channel] = delay
        events.extend(ev)
    # Pair imbalance alone cannot localize an engine. Suppress it while an engine
    # already has an active event at the pair trigger (never consult future events).
    index = data.index
    events = [e for e in events if e['channel'] != '双发差值' or
              not any(masks[ch][1][index.get_loc(e['first'])] for ch in TARGETS[:2])]
    for e in events:
        if e['channel'] == '双发差值':
            e['kind'] = '双发持续失配'
    return events, masks, delays


def tune(cal, limits, grouped):
    choices = []
    for scale in [1., 1.5, 2., 3., 4., 6., 8., 12.]:
        count = duration = 0
        for d, est in cal:
            ev, mask, _ = evaluate(d, est, limits, grouped, scale)
            count += len(ev)
            duration += np.logical_or.reduce([mask[c][0] for c in TARGETS]).sum()
        if duration:
            choices.append((scale, count*3600/duration))
    if not choices:
        raise ValueError('校准航次无可评秒')
    return min(choices, key=lambda x:(x[1] > BUDGET,abs(x[1]-BUDGET),x[0]))


def compact(values):
    return [round(float(v),2) if np.isfinite(v) else None for v in values]


def write_csv(output, rows, name, columns=None):
    pd.DataFrame(rows, columns=columns).to_csv(output/name, index=False, encoding='utf-8-sig')


def duration_rules(references, selected):
    history = {}
    for data in references:
        next_phase = data.phase.shift(-1)
        end_observed = (~data.gap).shift(-1,fill_value=False) if selected else next_phase != '观测不足'
        complete = (data.phase.isin([START,STOP,SEQUENCE,JOINT_STOP]) & next_phase.notna() &
                    end_observed & (data.age.shift(-1) == 1))
        for key, group in data[complete].groupby(['phase','side']):
            history.setdefault(key, []).append(group.age.max())
    return {k:(int(np.ceil(np.quantile(v,.95))),len(v)) for k,v in history.items() if len(v)>=3}


def transition_events(d, rules):
    events = []
    for i,(sec, phase, side, age, interrupted) in enumerate(d[['phase','side','age','interrupted']].itertuples()):
        if interrupted and i and sec == d.index[i-1]+1 and d.phase.iat[i-1] == START:
            phase, side = START, d.side.iat[i-1]
            kind = '启动中断'
        else:
            kind = '阶段持续超时'
        rule = rules.get((phase,side))
        if not rule or (kind != '启动中断' and age != rule[0]+1):
            continue
        for ch in TARGETS[:2]:
            if side not in ('双侧',ch) or (kind == '启动中断' and ch not in interrupted):
                continue
            events.append(dict(channel=ch,phase=phase,side=side,kind=kind,sign=0,start=int(sec),
                         first=int(sec),end=int(sec),row=int(d.row.iat[i]),actual=float(d[ch].iat[i]),
                         low=None,high=None,refs=rule[1],delay=None,strength=None,duration_limit=rule[0]))
    return events


def report_trend(output, trend):
    records = trend.to_json(orient='records', force_ascii=False)
    html = """<!doctype html><html lang="zh"><meta charset="utf-8"><title>whole 跨航次趋势</title>
<style>body{font:16px system-ui;margin:2rem auto;max-width:1180;color:#17293b}select{padding:6px;margin-right:1rem}#plot{height:900px}</style>
<h1>whole 跨航次趋势</h1><p>选择工况和通道。每个点代表一个航次，悬停可查看可评时长与覆盖率。空缺表示没有可用证据。</p>
<label>工况 <select id="phase"></select></label><label>通道 <select id="channel"></select></label><div id="plot"></div>
<script src="../../../draw/node_modules/plotly.js/dist/plotly.min.js"></script><script>
const rows=RECORDS;
for(const id of ['phase','channel']){const sel=document.getElementById(id); for(const v of new Set(rows.map(r=>r[id])))sel.add(new Option(v,v));sel.onchange=draw;}
channel.value='N_TC'; if(rows.some(r=>r.phase==='顺序启动'))phase.value='顺序启动';
function draw(){const d=rows.filter(r=>r.phase===phase.value&&r.channel===channel.value);
const historical=d.some(r=>r.history_scored>0);
const fields=['bias','fraction','delay','coverage','positive','negative'], names=[historical?'全量回看偏差':'典型偏差（原量纲）','持续异常占比','已完成响应延迟（秒）','可评覆盖率','正向累积','负向累积'];
if(historical){fields.splice(4,0,'history_bias');names.splice(4,0,'仅用此前航次的偏差');}
const traces=fields.map((f,i)=>({x:d.map(r=>String(r.run)),y:d.map(r=>r[f]),mode:'lines+markers',name:names[i],yaxis:i?'y'+(i+1):'y',customdata:d.map(r=>[historical&&i>=4?r.history_scored:r.scored,r.seconds,r.role,historical&&i>=4?(r.seconds?r.history_scored/r.seconds:0):r.coverage,r.z,r.direction]),hovertemplate:'轮次 %{x}　%{y:.3g}<br>%{customdata[2]}　可评 %{customdata[0]} / %{customdata[1]} 秒　覆盖 %{customdata[3]:.1%}<br>本轮 z %{customdata[4]:.2f}　%{customdata[5]}<extra></extra>'}));
let layout={showlegend:false,margin:{l:120,r:30,t:15,b:50},xaxis:{title:{text:'航次'},type:'category',categoryorder:'array',categoryarray:d.map(r=>String(r.run))}};
fields.forEach((_,i)=>layout[i?'yaxis'+(i+1):'yaxis']={domain:[(fields.length-1-i)/fields.length+.015,(fields.length-i)/fields.length-.015],title:{text:names[i]},automargin:true});
const markers=[];
if(d.some(r=>r.run===31))markers.push([31,'已知注入','#a3292d']);
const reset=d.find(r=>r.epoch==='可能重置，待核实');if(reset)markers.push([reset.run,reset.epoch,'#786194']);
const hit=d.find(r=>r.direction);if(hit)markers.push([hit.run,'首次'+hit.direction+'预警','#975000']);
layout.margin.t=85;
layout.shapes=markers.map(([x,label,color])=>({type:'line',xref:'x',yref:'paper',x0:String(x),x1:String(x),y0:0,y1:1,line:{color,dash:'dot',width:1}}));
layout.annotations=markers.map(([x,text,color],i)=>({x:String(x),xref:'x',y:1,yref:'paper',yshift:8+i*17,text,showarrow:false,font:{color}}));
Plotly.react('plot',traces,layout,{responsive:true,displaylogo:false});}draw();</script></html>"""
    bundle = (ROOT/'draw/node_modules/plotly.js/dist/plotly.min.js').read_text(encoding='utf-8')
    html = html.replace('RECORDS',records).replace(
        '<script src="../../../draw/node_modules/plotly.js/dist/plotly.min.js"></script>',
        '<script>'+bundle.replace('</script','<\\/script')+'</script>')
    (output/'跨航次趋势.html').write_text(html,encoding='utf-8')


def device_trends(trend, meta, pooled=False):
    required = ['device','epoch','order']
    mapping = meta.reindex(columns=required).reset_index()
    rows = trend.merge(mapping,on='run',how='left',validate='many_to_one')
    details = []
    for _, group in rows.groupby(['device','phase','channel'],dropna=False,sort=False):
        history = []
        pos = neg = 0.
        previous_epoch = None
        for r in group.sort_values('order',kind='stable').itertuples():
            if previous_epoch != r.epoch:
                pos = neg = 0.
            previous_epoch = r.epoch
            record = dict(run=r.run,phase=r.phase,channel=r.channel,prior_pos=pos,prior_neg=neg,
                          z=np.nan,positive=np.nan,negative=np.nan,direction='',status='')
            bias = r.history_bias if pooled else r.bias
            if pd.isna(r.device) or pd.isna(r.epoch) or pd.isna(r.order):
                record['status'] = '设备或批次未确认'
            elif r.role != '回放':
                record['status'] = r.role
                if r.role == '校准' and np.isfinite(r.bias):
                    history.append(r.bias)
            elif len(history) < 2:
                record['status'] = '历史偏差不足两轮' if pooled else '缺少两轮有效校准'
            elif not np.isfinite(bias):
                record['status'] = '本轮无可评偏差'
                pos = neg = 0.
            else:
                med = np.median(history)
                floor = 500 if r.channel == 'N_TC' else 1
                scale = max(floor,1.4826*np.median(abs(np.array(history)-med)))
                z = (bias-med)/scale
                pos,neg = max(0,pos+z-.5), max(0,neg-z-.5)
                direction = '向下' if neg >= 5 else ('向上' if pos >= 5 else '')
                record.update(status='可评',z=z,positive=pos,negative=neg,direction=direction,
                              baseline=med,scale=scale)
                if direction:
                    pos = neg = 0.
            if pooled and np.isfinite(bias):
                history.append(bias)
            details.append(record)
    return rows.merge(pd.DataFrame(details),on=['run','phase','channel'],validate='one_to_one')


def cooler_evidence(trend):
    focus = trend[(trend.channel == 'N_TC') & trend.run.isin((19,29,31))]
    hits = focus[focus.direction == '向下'].sort_values('order')
    notes = ['## 第 31 轮之前的冷却器趋势','',
             '按同设备历史顺序累计，第 7、9 轮校准后冻结基准。第 33 轮起从零计算，可能重置，待核实。'
             '正负方向每轮扣除 0.5，达到 5 触发，触发后两方向重新累计。缺少有效偏差时中断累计。','']
    if not hits.empty:
        r = hits.iloc[0]
        phases = '、'.join(hits.loc[hits.run==r.run,'phase'])
        distance = trend.loc[(trend.order>r.order) & (trend.run<=31),'run'].nunique()
        notes.append(f'首次向下提示在第 {r.run} 轮结束，工况为{phases}。距第 31 轮相隔 {distance} 个 whole 航次步长。')
    else:
        notes.append('第 19、29、31 轮均未触发冷却器向下跨航次预警。')
    notes.extend(['','下表按工况列出各轮标准化有符号偏差 z 和本轮累计后的负向值 C−。空缺表示不可评。'
                  '逐轮的偏差、覆盖率、异常占比、响应延迟和双向计算明细见跨航次指标。','',
                  '|工况|第 19 轮 z / C−|第 29 轮 z / C−|第 31 轮 z / C−|','|---|---:|---:|---:|'])
    for phase, group in focus.groupby('phase',sort=False):
        values = {r.run:f'{r.z:.2f} / {r.negative:.2f}' for r in group.itertuples() if np.isfinite(r.z)}
        notes.append('|'+phase+'|'+'|'.join(values.get(n,'—') for n in (19,29,31))+'|')
    notes.extend(['', '本批只有一个已知故障航次，校准之后、故障之前仅有两个评估航次。'
                  '向下提示表示相同工况下的异常偏低，对卡滞的预测能力仍需独立案例验证。'])
    return notes


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifest',type=Path,help='可选 CSV：run,trajectory,role 及 device,epoch,order,injection_s,failure_s')
    parser.add_argument('--scheme',choices=('ten','five'),default='ten',help='ten 使用原图十种工况，five 重现五类逐秒预警')
    args = parser.parse_args()
    selected = args.scheme == 'ten'
    output = SELECTED_OUTPUT if selected else OUTPUT
    phases = SELECTED_PHASES if selected else PHASES
    paths = sorted(SOURCE.glob('synth_plane11_*.csv'))
    pooled = selected and args.manifest is None
    meta = read_manifest(paths,args.manifest,pooled)
    output.mkdir(exist_ok=True,parents=True)
    cache = output/'逐秒回放'
    cache.mkdir(exist_ok=True)
    datasets, segments, checks = {}, [], []
    for path, run in zip(paths,meta.index):
        frame = pd.read_csv(path)
        cut = len(frame)//2 + 3
        if selected:
            original = classify_plot(path, frame, estimate_sample_rate(frame, 'T'))['phase']
            data = selected_seconds(frame, original)
            display = [span for span in original if span['label'] in phases]
            # Freeze the full-flight annotations; only test the scoring clock here.
            short = selected_seconds(frame.iloc[:cut], original)
        else:
            data = classify_seconds(seconds(frame))
            display = spans(frame,data)
            short = classify_seconds(seconds(frame.iloc[:cut]))
        datasets[run] = data
        segments.extend(dict(run=run,**span) for span in display)
        pd.testing.assert_frame_equal(short,data.loc[short.index])
        checks.append(dict(run=run,cut=cut,seconds=len(short),phase_prefix=None if selected else True,
                           fixed_label_prefix=True if selected else None))
    # Give each independent reference trajectory one vote, even with derived flights.
    reference = meta[meta.role == '参照']
    refs = [datasets[runs.index[0]] for _,runs in reference.groupby('trajectory')]
    ref_counts = {phase:sum(d.phase.eq(phase).any() for d in refs) for phase in phases}
    rules = duration_rules(refs, selected)
    outputs = {r:dict(sha256=hashlib.sha256(p.read_bytes()).hexdigest(),role=meta.role[r],events=[],
                      indices=[],bands={}) for p,r in zip(paths,meta.index)}
    if selected:
        for run, payload in outputs.items():
            payload['phase_signature'] = phase_signature([s for s in segments if s['run'] == run])
    trends, all_events, workload, rates = [], [], [], []
    eval_masks = {}
    cooler_masks = {}
    for grouped, method in METHODS.items():
        chronological = {}
        if pooled:
            summaries = {r:flight_reference(d,grouped,phases) for r,d in datasets.items()}
            models = {r:combine_references([v for j,v in summaries.items() if j != r]) for r in datasets}
            estimates_by_run = {r:{ch:estimates(d,models[r],ch,grouped,phases) for ch in CHANNELS}
                                for r,d in datasets.items()}
            cal = [(datasets[r], est) for r,est in estimates_by_run.items()]
            if grouped:
                past = []
                for r,d in datasets.items():
                    if len(past) >= MIN_REFS:
                        past_model = combine_references(past)
                        for ch in TARGETS:
                            residual = estimates(d,past_model,ch,True,phases).residual
                            for phase,g in residual.groupby(d.phase):
                                finite = g.dropna()
                                if len(finite):
                                    chronological[r,ch,phase] = (finite.median(),len(finite))
                    past.append(summaries[r])
        else:
            model = fit_reference(refs,grouped,phases)
            estimates_by_run = {r:{ch:estimates(d,model,ch,grouped,phases) for ch in CHANNELS}
                                for r,d in datasets.items() if meta.role[r]!='参照'}
            cal = [(datasets[r], estimates_by_run[r]) for r in meta.index[meta.role=='校准']]
        limits = calibrate(cal,grouped)
        scale, rate = tune(cal,limits,grouped)
        rates.append(dict(method=method,target=BUDGET,scale=scale,calibration_rate=rate))
        for run,d in datasets.items():
            role = meta.role[run]
            if pooled:
                model = models[run]
                others = [v for j,v in datasets.items() if j != run]
                if grouped:
                    rules = duration_rules(others,selected)
                    ref_counts = {phase:sum(v.phase.eq(phase).any() for v in others) for phase in phases}
            estimates_for_run = estimates_by_run.get(run)
            if pooled:
                outputs[run]['role'] = '全量对照'
            if role == '参照':
                events = []
                masks = {ch:(np.zeros(len(d),bool),np.zeros(len(d),bool)) for ch in CHANNELS}
                delays = {ch:np.full(len(d),np.nan) for ch in CHANNELS}
            else:
                events,masks,delays = evaluate(d,estimates_for_run,limits,grouped,scale)
                if grouped:
                    short = d.iloc[:checks[list(meta.index).index(run)]['seconds']]
                    se = {ch:estimates(short,model,ch,grouped,phases) for ch in CHANNELS}
                    short_events,*_ = evaluate(short,se,limits,grouped,scale)
                    fields = ['channel','phase','kind','first','actual','low','high','refs','delay']
                    assert [[e[k] for k in fields] for e in short_events] == [
                        [e[k] for k in fields] for e in events if e['first']<=short.index[-1]]
            mask = np.logical_or.reduce([masks[ch][0] for ch in TARGETS])
            eval_masks[run,method] = set(d.index[mask])
            cooler_masks[run,method] = set(d.index[masks['N_TC'][0]])
            workload.append(dict(run=run,role=role,method=method,scored=int(mask.sum()),events=len(events),
                                 per_hour=len(events)*3600/mask.sum() if mask.any() else None))
            if grouped and role != '参照':
                # Duration checks have their own denominator and are tabulated separately.
                extra = transition_events(d,rules)
                events = events + extra
                assert [e['first'] for e in transition_events(short,rules)] == [e['first'] for e in extra if e['first']<=short.index[-1]]
            workload[-1]['transition_events'] = sum(e['kind'] in ('启动中断','阶段持续超时') for e in events)
            workload[-1]['total_review'] = len(events)
            for e in events:
                inject, failure = (meta.loc[run].get(k,np.nan) for k in ('injection_s','failure_s'))
                all_events.append(dict(run=run,method=method,**e,injection_delay=e['first']-inject,
                                       failure_lead=failure-e['first']))
            if not grouped:
                continue
            out = outputs[run]
            out.update(events=sorted(events,key=lambda e:e['first']), indices=d.row.astype(int).tolist())
            for ch in TARGETS:
                ok, flagged = masks[ch]
                if estimates_for_run:
                    est = estimates_for_run[ch]
                    out['bands'][ch] = dict(low=compact((est.center-scale*est.down).where(ok)),
                                            high=compact((est.center+scale*est.up).where(ok)))
                for phase in phases:
                    which = (d.phase == phase).to_numpy()
                    usable = which & ok
                    delay = delays[ch][usable]
                    if role == '参照':
                        reason = '用于建立历史参照'
                    elif not which.any():
                        reason = '本航次没有此工况'
                    elif not usable.any():
                        reason = '同条件历史参照或校准覆盖不足'
                    elif usable.sum() < which.sum():
                        reason = '部分秒缺少有效观测、同条件参照或校准'
                    else:
                        reason = ''
                    hist_bias,hist_n = chronological.get((run,ch,phase),(np.nan,0))
                    trends.append(dict(history_bias=hist_bias,history_scored=hist_n,reason=reason,ref_runs=int(ref_counts[phase]),run=run,role=role,phase=phase,channel=ch,seconds=int(which.sum()),
                        scored=int(usable.sum()),coverage=usable.sum()/which.sum() if which.any() else None,
                        bias=estimates_for_run[ch].residual[usable].median() if usable.any() else None,
                        fraction=flagged[usable].mean() if usable.any() else None,
                        delay=np.nanmedian(delay) if np.isfinite(delay).any() else None))
            out['coverage'] = {ch:int(masks[ch][0].sum()) for ch in TARGETS}
    trend = device_trends(pd.DataFrame(trends),meta,pooled)
    alarms = trend[trend.direction.ne('')]
    for run, payload in outputs.items():
        group = trend[trend.run == run]
        if meta.role[run] == '回放':
            payload['flightTrend'] = dict(eligible=int(group.status.eq('可评').sum()),
                epoch=str(group.epoch.iloc[0]), alerts=[
                    f'{r.phase} · {r.channel} {r.direction}' for r in group[group.direction.ne('')].itertuples()])
    for p,run in zip(paths,meta.index):
        out = outputs[run]
        with gzip.open(cache/(p.stem+'.json.gz.tmp'),'wt',encoding='utf-8') as stream:
            json.dump(out,stream,ensure_ascii=False,allow_nan=False,separators=(',',':'))
        (cache/(p.stem+'.json.gz.tmp')).replace(cache/(p.stem+'.json.gz'))
    active_cache = {p.stem+'.json.gz' for p in paths}
    for cached in cache.glob('synth_plane11_*.json.gz'):
        if cached.name not in active_cache:
            cached.unlink()
    write_csv(output, trend,'跨航次指标.csv')
    write_csv(output, segments,'工况切换.csv')
    write_csv(output, all_events,'逐事件明细.csv',EVENT_COLUMNS)
    write_csv(output, workload,'逐航次复核量.csv')
    write_csv(output, rates,'校准工作量.csv')
    write_csv(output, meta.reset_index(),'航次分组.csv')
    write_csv(output, alarms,'设备累积和提示.csv')
    report_trend(output, trend)
    matched_comparison(output, all_events,meta,eval_masks,cooler_masks)
    severe_comparison(output, all_events,meta)
    write_summary(output, phases, meta, trend, workload, args.manifest, pooled)
    checks_frame = pd.DataFrame(checks).assign(event_prefix=[True if meta.role[r] != '参照' else None for r in meta.index])
    write_csv(output, checks_frame,'截断一致性.csv')
    print(pd.DataFrame(rates).to_string(index=False))
    print('whole', len(paths), 'output', output)


def matched_comparison(output, events,meta,masks,cooler_masks):
    # Retrospective equal review budget, restricted to seconds both methods scored.
    ev = pd.DataFrame(events,columns=EVENT_COLUMNS)
    held = meta.index[meta.role=='回放']
    rows = []
    for target in ('全部','N_TC'):
        selected_masks = cooler_masks if target=='N_TC' else masks
        eligible = {r:selected_masks[r,'全程统一'] & selected_masks[r,'分工况'] for r in held}
        common = sum(map(len,eligible.values()))/3600
        candidates = {m:[e for e in ev.to_dict('records') if e['method']==m and
                         (target=='全部' or e['channel']==target) and np.isfinite(e['strength']) and
                         e['first'] in eligible.get(e['run'],set())] for m in METHODS.values()}
        budget = min(int(np.ceil(common*BUDGET)),*(len(v) for v in candidates.values()))
        for m,group in candidates.items():
            selected = sorted(group,key=lambda e:(-e['strength'],e['run'],e['first']))[:budget]
            for run in held:
                timed = [e['first'] for e in selected if e['run']==run]
                cooler = [e['first'] for e in selected if e['run']==run and e['channel']=='N_TC' and e['sign']<0]
                rows.append(dict(target=target,method=m,run=run,reviewed=len(timed),first=min(timed,default=None),
                        first_low_cooler=min(cooler,default=None),common_hours=common,budget=budget))
    write_csv(output, rows,'等工作量复核.csv')


def severe_comparison(output, events,meta):
    historic = pd.read_csv(ROOT/'analysis/plane11-2/whole参照卡滞回放.csv').set_index('轮次')
    held = meta.index[meta.role == '回放']
    historic = historic.loc[held]
    budget = int(historic['低速事件数'].sum())
    candidates = sorted((e for e in events if e['run'] in held and e['method']=='分工况' and
                         e['channel']=='N_TC' and e['sign']<0), key=lambda e:(-e['strength'],e['run'],e['first']))
    top = candidates[:budget]
    rows = []
    for r in held:
        first = min((e['first'] for e in candidates if e['run']==r),default=np.nan)
        reviewed = min((e['first'] for e in top if e['run']==r),default=np.nan)
        old = historic.at[r,'首次提示秒']
        rows.append(dict(run=r,historical=old,new_first=first,equal_budget_first=reviewed,
                         difference_s=old-first,review_budget=budget))
    write_csv(output, rows,'冷却器历史规则对照.csv')


def write_summary(output, phases, meta, trend, workload, manifest, pooled=False):
    comparison = pd.read_csv(output/'冷却器历史规则对照.csv').set_index('run')
    if pooled:
        lines = ['# whole 十工况全量探索', '',
                 f'{len(meta)} 轮全部参与。每轮的参照区间与启停耗时上限用其他航次建立，持续时间与幅度倍率用全部航次汇总校准。第 31 轮与其他航次同等处理。','',
                 '跨航次提示使用另一套按日期计算的偏差。每轮只与此前同条件的至少三个航次比较，然后用此前至少两个有效航次偏差的中位数与 MAD 标准化并累计。没有足够历史时标记不可评。'
                 '第 33 轮重新累计，历史基准仍由此前航次给出。跨航次指标中的 history_bias 和 history_scored 对应这一计算；bias、scored、fraction 和 delay 来自全量回看。','',
                 '## 冷却器向下提示','',
                 '|轮次|工况|可评秒数 / 工况秒数|历史偏差|z|负向累积|','|---|---|---:|---:|---:|---:|']
        flags = trend[(trend.channel == 'N_TC') & (trend.direction == '向下')].sort_values('order')
        for r in flags.itertuples():
            lines.append(f'|{r.run}|{r.phase}|{r.history_scored} / {r.seconds}|{r.history_bias:.1f}|{r.z:.2f}|{r.negative:.2f}|')
        for run in (19,29,31):
            if run in meta.index and run not in flags.run.values:
                lines.append(f'第 {run} 轮未触发冷却器向下跨航次提示。')
        if 31 in comparison.index:
            lines.extend(['',f'第 31 轮十工况回看首次冷却器低侧事件在第 {comparison.loc[31,"new_first"]:g} 秒。十工况标签在航次结束后确定。'])
        lines.extend(['','[跨航次趋势](跨航次趋势.html) · [逐事件明细](逐事件明细.csv) · [每轮复核量](逐航次复核量.csv) · [指标与覆盖率](跨航次指标.csv)'])
        (output/'回放说明.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
        return
    selected = phases == SELECTED_PHASES
    report = ['# whole 十工况异常检测' if selected else '# whole 大工况回放结果', '',
              ('使用原始曲线全程工况的航后标签，十种工况分别建立参照。只评分完整落在同一选定标签内的秒。'
               '标签依赖整段轨迹，表内时间是事后定位到原曲线的时间，无法据此推算实时预警提前量。'
               '启动前两组按 N_TC 定义，区间只能衡量已观察状态内的异常，无法判断本应进入哪种状态。'
               if selected else '五类工况按时间顺序逐秒确认。'), '',
              f'共 {len(meta)} 轮，{(meta.role=="参照").sum()} 轮建立参照，{(meta.role=="校准").sum()} 轮校准，{(meta.role=="回放").sum()} 轮按冻结参数回放。'
              '参照与校准目录标签只表示数据来源。健康状态仍需结合仿真日志复核。','',
              '## 当前目录中的已知注入航次','',
              '|轮次|首次冷却器低侧提示（秒）|既有严重低速提示（秒）|提示时间差（秒）|',
              '|---|---:|---:|---:|']
    for r in comparison.index.intersection([16,31]):
        e = comparison.loc[r]
        report.append(f'|{r:04}|{e.new_first:g}|{e.historical:g}|{e.difference_s:g}|')
    if selected and 31 in meta.index and not manifest:
        report.extend(['',*cooler_evidence(trend),''])
    report.extend(['','所有秒数从文件首个时间戳起算。已知案例曾用于卡滞研究。提示时间差只比较两条规则，'
                  '现有数据缺少注入时刻、失效判据时刻、独立故障航次和设备维修履历。','',
                  '## 回放工作量与覆盖','',
                  '|方法|可评小时¹|幅度与响应事件|单列启停事件|复核条目合计|','|---|---:|---:|---:|---:|'])
    w = pd.DataFrame(workload)
    for method,g in w[w.role=='回放'].groupby('method'):
        report.append(f'|{method}|{g.scored.sum()/3600:.2f}|{g.events.sum()}|{g.transition_events.sum()}|{g.total_review.sum()}|')
    report.extend(['','¹ 任一目标通道可评分的秒数，每秒只计一次。启停耗时与中断单列，以阶段为单位。','',
             '|工况|含该工况的参照航次数|回放时长（秒）|K1 可评（秒）|K2 可评（秒）|N_TC 可评（秒）|','|---|---:|---:|---:|---:|---:|'])
    for phase in phases:
        g=trend[(trend.role=='回放') & (trend.phase==phase)].groupby('channel').sum(numeric_only=True)
        refs = trend.loc[trend.phase == phase,"ref_runs"].iloc[0]
        report.append(f'|{phase}|{refs}|{g.at["K1","seconds"]:.0f}|{g.at["K1","scored"]:.0f}|{g.at["K2","scored"]:.0f}|{g.at["N_TC","scored"]:.0f}|')
    report.extend(['','## 如何读对照结果','',
        '校准组用同一预算（每可评小时 1 个幅度或响应候选）选择幅度倍率。冻结倍率后的实际复核量见上表。'
        '等工作量表另取两种方法共同可评的时段，按首次提示时的证据强度排序、每种方法取相同条数。'
        '此项是事后复核排序。冷却器专项目标若有一种方法没有候选，可对比预算为零。','',
        '历史规则对照表沿用已有严重低速规则的 whole 回放结果，使用相同的回放航次，按旧规则实际产生的冷却器事件数设置复核名额。'
        '该历史规则使用的参照池、可评时段和时间分辨率与本次模型不同。','',
        '## 参照与趋势口径','',
        '分工况参照要求同一条件至少三个不同航次，每个航次一票。启动和停机按侧别与经过时间对齐；'
        '运行段按负荷邻域估计区间，并在邻域内按连续负荷修正。只有双发空中运行使用高度带。' +
        ('十工况划分严格沿用全程工况标签。' if selected else '因果地空识别使用当时已观察到的地面高度。'),'',
        '参考和校准均早于回放。' + ('已按清单检查基础轨迹分组。' if manifest else
        '当前没有基础轨迹或随机种子映射，暂按不同文件视为不同航次。共享基础轨迹的可能性仍待核实。'), '',
        '跨航次图在每个工况、每个通道分别展示典型有符号偏差、已触发且仍偏离的秒数占比、已完成响应的中位延迟和可评覆盖率。'
        '尚未完成的响应由逐事件明细记录。设备级累积和只有在提供设备身份、维护批次及顺序后才启用。','',
        '事件表中 first、start、end、recovered 分别为首次提示、偏离开始、末次偏离、确认原偏差结束的秒数。'
        'row 是首次提示对应的零基原始样本索引。refs 是参与该估计的历史航次数。'
        '启动中断与超时事件用 duration_limit 表示参考耗时上限，转速区间留空。','',
        '[跨航次趋势](跨航次趋势.html) · [逐事件明细](逐事件明细.csv) · [工况切换](工况切换.csv) · [覆盖与指标](跨航次指标.csv) · [等工作量复核](等工作量复核.csv)'])
    (output/'回放说明.md').write_text('\n'.join(report)+'\n',encoding='utf-8')


if __name__ == '__main__':
    main()

