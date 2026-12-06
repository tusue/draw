"""Causal one-second operating phases for plane11 recordings."""
import re

import numpy as np
import pandas as pd

PATTERN = re.compile(r'synth_plane11_(\d{8}_\d{6})_(\d{4})\.(?:csv|txt)', re.I)
TARGETS = ('K1', 'K2', 'N_TC')
START, SOLO, GROUND, AIR, STOP = PHASES = ('启动过程', '单发运行', '双发地面运行', '双发空中运行', '停机降速')
UNKNOWN = '观测不足'
SIDES = ('', 'K1', 'K2', '双侧')


PRE_LOW, PRE_HIGH, SEQUENCE, WARMUP, CLIMB, LEVEL, DESCENT, STANDBY, JOINT_STOP, AFTER = SELECTED_PHASES = (
    '启动前 · N_TC 低位', '启动前 · N_TC 高转速', '顺序启动', '起飞前热身', '空中爬升',
    '空中高度平稳', '空中下降', '停机前待机', '共同停机降速', '停机后',
)
AIR_PHASES = (CLIMB, LEVEL, DESCENT)
OUTSIDE = '未选工况'


def selected_seconds(frame, phase_spans):
    """Score only complete seconds entirely within one of the plotted phase labels."""
    data = seconds(frame)
    labels = np.full(len(frame), OUTSIDE, dtype=object)
    for span in phase_spans:
        if span['label'] in SELECTED_PHASES:
            labels[span['start']:span['end']+1] = span['label']
    # Adjacent display spans can acquire the same label during altitude review.
    # Compare contiguous label IDs, so a short excursion inside the second is caught.
    changes = np.cumsum(np.r_[False, labels[1:] != labels[:-1]])
    end = data.row.to_numpy(dtype=int)
    begin = np.maximum(0, end - 15)
    usable = (~data.gap.to_numpy()) & (changes[begin] == changes[end])
    data['phase'] = np.where(usable, labels[end], UNKNOWN)
    data['side'] = np.where(data.phase.isin((SEQUENCE, JOINT_STOP)), '双侧', '')
    reset = data.phase.ne(data.phase.shift()) | data.index.to_series().diff().ne(1)
    data['age'] = data.groupby(reset.cumsum()).cumcount() + 1
    data['interrupted'] = ''
    return data


def seconds(frame):
    """Use completed elapsed seconds only. Never close a bin using a future sample."""
    columns = ['H_p', *TARGETS]
    if not {'T', *columns} <= set(frame) or frame.empty:
        raise ValueError('缺少时间或测量列')
    clock = pd.to_timedelta(frame['T'], errors='coerce').dt.total_seconds().to_numpy()
    if not np.isfinite(clock).all():
        raise ValueError('时间列存在无法解析的读数')
    delta = np.diff(clock, prepend=clock[0])
    delta[delta < -43200] += 86400
    if (delta[1:] <= 0).any():
        raise ValueError('时间戳重复或倒序，无法进行逐秒回放')
    ticks = np.cumsum(np.rint(delta * 1000).astype('int64'))
    bins = (ticks + 999) // 1000
    values = frame[columns].apply(pd.to_numeric, errors='coerce').replace([np.inf, -np.inf], np.nan)
    invalid = values.fillna(0).eq(0).all(axis=1)
    # plane11 records at 16 Hz. A missing sample interrupts scoring for that second.
    groups = values.mask(invalid, axis=0).groupby(bins)
    result = groups.median().where(groups.count().eq(16))
    ends = pd.Series(np.arange(len(frame))).groupby(bins).last()
    complete = (ticks[ends] == ends.index.to_numpy() * 1000)
    result['row'] = ends
    result['gap'] = pd.Series((delta > .065) | invalid.to_numpy()).groupby(bins).any() | ~complete
    result = result.loc[(result.index > 0) & (result.index <= ticks[-1] // 1000)].copy()
    return result


def classify_seconds(data):
    state = ['off', 'off']
    low = [0, 0]
    sudden = [False, False]
    prior_rpm = [0., 0.]
    ever = False
    air = False
    ground = None
    height_count = 0
    previous = -1
    records = []
    old_key = None
    age = 0
    for sec, height, left, right, cooler, row, gap in data.itertuples():
        broken = gap or not np.isfinite([left, right]).all()
        if broken or sec != previous + 1:
            state = ['off', 'off']
            low = [0, 0]
            height_count = 0
            sudden = [False, False]
            prior_rpm = [0., 0.]
            old_key = None
        previous = sec
        interrupted = ''
        if broken:
            phase, side = UNKNOWN, 0
        else:
            if ground is None and np.isfinite(height) and max(left, right) < 65:
                ground = height
            for i, rpm in enumerate((left, right)):
                prior = state[i]
                low[i] = low[i] + 1 if rpm < 60 else 0
                if low[i] == 1:
                    sudden[i] = prior_rpm[i] - rpm >= 20
                peer = (right, left)[i]
                hold = 30 if sudden[i] and peer >= 65 else 4
                if prior == 'on' and low[i] < hold:
                    continue
                if rpm >= 65:
                    state[i] = 'on'
                    ever = True
                elif prior == 'on' or (prior == 'stopping' and rpm > 0):
                    state[i] = 'stopping'
                elif prior == 'off' and 0 < rpm < 5 and (right, left)[i] >= 65:
                    # Keep low-level turning on the inactive side visible to the solo baseline.
                    state[i] = 'off'
                elif rpm > 0:
                    state[i] = 'starting'
                else:
                    state[i] = 'off'
                    if prior == 'starting':
                        interrupted += SIDES[i + 1]
            prior_rpm = [left, right]
            def mask(status):
                return int(state[0] == status) + 2 * int(state[1] == status)
            side = mask('stopping') or mask('starting') or mask('on')
            if mask('stopping'):
                phase = STOP
            elif mask('starting'):
                phase = START
            elif mask('on') == 3:
                if ground is not None and np.isfinite(height):
                    candidate = height <= ground + 35 if air else height > ground + 100
                    height_count = height_count + 1 if candidate else 0
                    if height_count >= 10:
                        air = not air
                        height_count = 0
                else:
                    height_count = 0
                phase = (AIR if air else GROUND) if ground is not None else UNKNOWN
            elif side:
                phase = SOLO
            else:
                phase = '停机后' if ever else '启动前'
            if mask('on') != 3:
                height_count = 0
        key = phase, side
        age = age + 1 if key == old_key else 1
        old_key = key
        records.append((phase, SIDES[side], age, interrupted))
    out = data.copy()
    out[['phase', 'side', 'age', 'interrupted']] = pd.DataFrame(records, index=data.index,
                                                         columns=['phase','side','age','interrupted'])
    return out


def spans(frame, data):
    # A new label begins at its confirmation sample. A gap ends the previous band.
    changes = {0: (UNKNOWN, '')}
    last_sec = 0
    last_row = 0
    for s, row, phase, side in data[['row','phase','side']].itertuples():
        if s != last_sec + 1 or phase == UNKNOWN:
            changes[min(last_row + 1, int(row))] = (UNKNOWN, '')
        changes[int(row)] = (phase, side)
        last_sec, last_row = s, int(row)
    keys = []
    for row, key in sorted(changes.items()):
        if not keys or keys[-1][1] != key:
            keys.append((row, key))
    t = frame['T'].to_numpy()
    return [dict(label=phase, side=side, start=a, end=b-1, first=str(t[a]), last=str(t[b-1]),
                 seconds=round((b-a)/16, 2)) for ((a, (phase, side)), (b, _)) in
            zip(keys, keys[1:] + [(len(t), None)])]


def classify(path, frame, rate=None):
    match = PATTERN.fullmatch(path.name)
    if not match:
        return None
    try:
        data = classify_seconds(seconds(frame))
    except ValueError as exc:
        return {'notice': str(exc)}
    from .monitor import overlay
    return dict(phase=spans(frame, data), injected=match[2] in {'0016','0031'},
                monitoring=overlay(path))

