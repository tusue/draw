"""Historical references and causal event detection for plane11."""
import gzip
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from .monitor_conditions import (AIR, GROUND, PHASES, START, STOP, TARGETS, AIR_PHASES,
                                 WARMUP, STANDBY, SEQUENCE, JOINT_STOP)

OUTPUT = Path(__file__).resolve().parents[2] / 'analysis' / 'plane11' / 'whole大工况预警'
SELECTED_OUTPUT = OUTPUT.with_name('whole十工况检测')
CHANNELS = (*TARGETS, '双发差值')
FLOOR = {'K1': 1., 'K2': 1., 'N_TC': 500., '双发差值': 1.}
MIN_REFS = 3
RECOVERY = 3


def phase_signature(spans):
    labels = [(s['start'], s['end'], s['label']) for s in spans]
    return hashlib.sha256(json.dumps(labels).encode()).hexdigest()


def overlay(path, output=OUTPUT, selected=None):
    file = output / '逐秒回放' / (path.stem + '.json.gz')
    if file.is_file():
        with gzip.open(file, 'rt', encoding='utf-8') as stream:
            payload = json.load(stream)
        if selected is not None and payload.pop('phase_signature', None) != phase_signature(selected):
            return {'notice': '原图工况已变化，请重新生成十工况检测结果。'}
        if payload.pop('sha256') == hashlib.sha256(path.read_bytes()).hexdigest():
            return payload
    return {'notice': '当前文件没有匹配的 whole 历史回放结果。'}


def flight_features(data, channel, grouped, phases=PHASES):
    phase = data.phase
    active = phase.isin(phases)
    dual = phase.isin((GROUND, AIR, WARMUP, STANDBY, *AIR_PHASES))
    transition = phase.isin((START, STOP, SEQUENCE, JOINT_STOP))
    own = data.K1 - data.K2 if channel == '双发差值' else data[channel]
    if channel == '双发差值':
        active &= dual
    if channel == 'N_TC':
        load = (data.K1 + data.K2) / 2
    elif channel in TARGETS[:2]:
        load = data['K2' if channel == 'K1' else 'K1']
    else:
        load = (data.K1 + data.K2) / 2
    # A bounded correction based only on the preceding trajectory; a sustained drift
    # remains visible because the current level never enters its own reference key.
    correction = pd.Series(0., index=data.index)
    if channel in TARGETS[:2] and grouped:
        correction = ((own.shift(1) - own.shift(4)) / 3).clip(-1, 1).fillna(0)
        correction = correction.where(data.age > 4, 0)
    age = ((data.age - 1) // 10).clip(upper=12)
    bucket = (load // 8).fillna(-1)
    other = (data.K1 - data.K2).abs() // 10 if channel == 'N_TC' else 0
    table = pd.DataFrame(dict(phase=phase, side=data.side, progress=age.where(transition, 0),
                         load=bucket.where(~transition, 0), balance=other,
                         height=(data.H_p // 2000).where(phase.isin((AIR, *AIR_PHASES)), 0)), index=data.index)
    if not grouped:
        table.loc[:, ['phase','side']] = '*'
        table.loc[:, ['progress','load','balance','height']] = 0
    valid = active & table.notna().all(axis=1) & own.notna()
    # Linear interpolation within load bins accounts for continuous load changes.
    use_load = ~transition & grouped
    x = load.where(use_load, 0)
    table['x'] = x
    table['y'] = (own - correction).where(valid)
    return table, own, correction, valid


KEY = ['phase','side','progress','load','balance','height']


def flight_reference(data, grouped, phases):
    summaries = {}
    for channel in CHANNELS:
        rows = []
        table, *_ = flight_features(data, channel, grouped, phases)
        for key, g in table.dropna().groupby(KEY, sort=False):
            if len(g) < 3:
                continue
            x, y = g.x.to_numpy(), g.y.to_numpy()
            dx = x - x.mean()
            slope = (dx @ (y - y.mean())) / (dx @ dx + len(x))
            center_x = (key[3] + .5) * 8 if grouped and key[0] not in (START, STOP, SEQUENCE, JOINT_STOP) else 0
            q = np.quantile(y - slope * (x - center_x), [.05,.5,.95])
            rows.append((*key, *q, slope, center_x))
        summaries[channel] = pd.DataFrame(rows, columns=KEY + ['lo','mid','hi','slope','origin'])
    return summaries


def combine_references(summaries):
    models = {}
    for channel in CHANNELS:
        fields = ['lo','mid','hi','slope','origin']
        groups = pd.concat([s[channel] for s in summaries], ignore_index=True).groupby(KEY)
        model = groups[fields].median()
        model['refs'] = groups.size()
        model['lo'] = groups.lo.quantile(.1)
        model['hi'] = groups.hi.quantile(.9)
        models[channel] = model
    return models


def fit_reference(flights, grouped, phases=PHASES):
    return combine_references([flight_reference(data, grouped, phases) for data in flights])


def estimates(data, model, channel, grouped, phases=PHASES):
    table, own, correction, valid = flight_features(data, channel, grouped, phases)
    ref = table.join(model[channel], on=KEY)
    center = ref.mid + ref.slope * (table.x - ref.origin) + correction
    ok = valid & (ref.refs >= MIN_REFS)
    out = pd.DataFrame(dict(actual=own, center=center.where(ok), refs=ref.refs.fillna(0).astype(int),
                            down=(ref.mid-ref.lo).clip(lower=FLOOR[channel]).where(ok),
                            up=(ref.hi-ref.mid).clip(lower=FLOOR[channel]).where(ok)))
    out['residual'] = own - out.center
    out['score'] = out.residual / out.up.where(out.residual >= 0, out.down)
    return out


def response(data, est, channel):
    """After a five-second change in expected speed, time until half-response."""
    expected = est.center.to_numpy()
    actual = est.actual.to_numpy()
    age = data.age.to_numpy()
    result = np.full(len(data), np.nan)
    waiting = np.zeros(len(data), dtype=int)
    direction = np.zeros(len(data), dtype=int)
    elapsed = 0
    recent = est.center.rolling(6, min_periods=6).count().eq(6).to_numpy()
    for i in range(5, len(data)):
        if age[i] <= 5 or not recent[i]:
            elapsed = 0
            continue
        if not elapsed:
            change = expected[i] - expected[i-5]
            if abs(change) < 3 * FLOOR[channel]:
                continue
            sign = 1 if change > 0 else -1
            goal = expected[i-5] + .5 * change
            elapsed = 1
        if sign * (actual[i] - goal) >= 0:
            result[i] = elapsed - 1
            elapsed = 0
        elif sign * (expected[i] - goal) < 0:
            elapsed = 0
        else:
            waiting[i] = elapsed
            direction[i] = -sign
            elapsed += 1
    return result, waiting, direction


def runs(values):
    edges = np.r_[0, np.flatnonzero(values[1:] != values[:-1]) + 1, len(values)]
    return zip(edges[:-1], edges[1:])


def calibrate(calibration, grouped):
    """Estimate phase-specific persistence and response limits from separate flights."""
    samples = {}
    for data, estimates_by_channel in calibration:
        for ch, est in estimates_by_channel.items():
            delays, _, _ = response(data, est, ch)
            group = data.phase if grouped else pd.Series('*', index=data.index)
            for phase in group.unique():
                mask = (group == phase).to_numpy() & est.score.notna().to_numpy()
                if not mask.any():
                    continue
                scores = est.score.to_numpy()
                sign = np.where(mask & (abs(scores) > 1), np.sign(scores), 0)
                durations = [b-a for a,b in runs(sign) if sign[a]]
                completed = delays[mask & np.isfinite(delays)]
                samples.setdefault((phase,ch), []).append((
                    np.quantile(durations,.95) if durations else 2,
                    np.quantile(completed,.95) if len(completed) else np.nan))
    limits = {}
    for key, records in samples.items():
        times, delay = np.array(records).T
        limits[key] = (int(np.clip(np.ceil(np.median(times)), 3, 30)),
                       int(max(3, np.ceil(np.nanmedian(delay)))) if np.isfinite(delay).any() else None)
    return limits


def detect(data, est, channel, limits, grouped, scale):
    """All trigger decisions use the evidence available at the current second."""
    measured_delay, waiting, direction = response(data, est, channel)
    events = []
    active = None
    old = None
    streak = recovery = 0
    times = data.index.to_numpy()
    rows = data.row.to_numpy()
    phases = data.phase.to_numpy()
    sides = data.side.to_numpy()
    values, centers, down, up, scores, refs = (est[k].to_numpy() for k in
                                                ('actual','center','down','up','score','refs'))
    covered = np.zeros(len(data), dtype=bool)
    flagged = np.zeros(len(data), dtype=bool)
    previous_sign = recovery_sign = 0
    for i, sec in enumerate(times):
        phase = phases[i]
        setting = limits.get((phase if grouped else '*',channel))
        valid = setting is not None and np.isfinite(scores[i])
        key = (phase, sides[i])
        if key != old or not valid or (i and sec != times[i-1]+1):
            if active:
                active['closure'] = '工况切换' if key != old else '观测或参照中断'
            active = None
            previous_sign = streak = recovery = 0
        old = key
        if not valid:
            continue
        covered[i] = True
        duration, delay = setting
        delayed = delay is not None and waiting[i] >= delay * scale
        sign = int(np.sign(scores[i])) if abs(scores[i]) > scale else 0
        if delayed:
            if sign and sign != direction[i]:
                delayed = False
            else:
                sign = direction[i]
        if sign != previous_sign:
            streak = 0
        previous_sign = sign
        streak = streak + 1 if sign else 0
        if active and sign == active['sign']:
            recovery = 0
        elif active:
            recovery = recovery + 1 if sign == recovery_sign else 1
            recovery_sign = sign
            if recovery >= RECOVERY:
                active.update(closure='连续恢复确认' if sign == 0 else '原偏差方向结束', recovered=int(sec))
                active = None
                recovery = 0
        if sign and (streak >= duration or delayed) and active is None:
            label = '响应延迟' if delayed else ('持续偏低' if sign < 0 else '持续偏高')
            active = dict(channel=channel, phase=phase, side=sides[i], kind=label, sign=int(sign),
                          start=int(sec-streak+1), first=int(sec), end=int(sec), row=int(rows[i]),
                          actual=round(values[i],3), low=round(centers[i]-scale*down[i],3),
                          high=round(centers[i]+scale*up[i],3), refs=int(refs[i]),
                          delay=int(waiting[i]) if delayed else None, center=round(centers[i],3),
                          closure='记录结束', recovered=None)
            events.append(active)
        if active and sign == active['sign']:
            active['end'] = int(sec)
            flagged[i] = True
    return events, covered, flagged, measured_delay

