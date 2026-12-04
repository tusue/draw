"""16 Hz features on contiguous intervals of the original ten plot phases."""
import numpy as np
import pandas as pd

from backend.conditions import classify
from backend.monitor_conditions import AIR_PHASES, AFTER, JOINT_STOP, PRE_HIGH, SELECTED_PHASES, SEQUENCE, TARGETS

HZ, WIDTH, STEP = 16, 256, 64
BANDS = ((0, .25), (.25, 1), (1, 4), (4, 8))
TRANSITIONS = (SEQUENCE, JOINT_STOP)
GROUPS = ('水平', '动态', '频谱', '关系')
KEYS = ['轮次', '工况', '片段', '类型', '起行', '末行', '起秒', '末秒', '进度', '高度带', 'K1负荷', 'K2负荷']
FREQ = np.fft.rfftfreq(WIDTH, 1 / HZ)
HANN = np.hanning(WIDTH)
MASKS = [(FREQ > 0) & (FREQ >= lo) & ((FREQ < hi) if hi < 8 else (FREQ <= hi)) for lo, hi in BANDS]
BAND_NAMES = [f'{lo:g}–{hi:g}Hz' for lo, hi in BANDS]


def clock(frame):
    t = pd.to_timedelta(frame['T'], errors='raise').dt.total_seconds().to_numpy()
    delta = np.diff(t, prepend=t[0])
    delta[delta < -43200] += 86400
    if not np.isfinite(delta).all() or np.any(delta[1:] <= 0):
        raise ValueError('时间戳无效或倒序')
    if abs(np.median(delta[1:]) - 1 / HZ) > .002:
        raise ValueError('时频特征要求原始 16 Hz 记录')
    return np.round(delta.cumsum(), 3), np.r_[False, abs(delta[1:] - 1 / HZ) > .002]


def divide(a, b):
    return np.divide(a, b, out=np.full(np.broadcast_shapes(np.shape(a), np.shape(b)), np.nan), where=b > 1e-12)


def corr(a, b):
    a = a - a.mean(1, keepdims=True)
    b = b - b.mean(1, keepdims=True)
    return divide((a*b).sum(1), np.sqrt((a*a).sum(1)*(b*b).sum(1)))


def feature_block(x):
    """Input shape (windows, samples, channels), start points four seconds apart."""
    count, size, _ = x.shape
    out = {}
    def add(group, target, key, value):
        out['|'.join((group, target, key))] = value

    axis = (np.arange(size) - (size-1)/2) / HZ
    q = np.quantile(x, [.05, .25, .5, .75, .95], axis=1)
    slope = (x*axis[None, :, None]).sum(1) / (axis@axis)
    y = x - x.mean(1, keepdims=True) - slope[:, None, :]*axis[None, :, None]
    dx = np.diff(x, axis=1)*HZ
    for j, name in enumerate(TARGETS):
        same = np.zeros(count, dtype=int)
        longest = same.copy()
        for col in dx[:, :, j].T:
            same = np.where(col == 0, same+1, 0)
            longest = np.maximum(longest, same)
        for key, value in [('中位数', q[2]), ('P05', q[0]), ('P95', q[4]), ('四分位距', q[3]-q[1]),
                           ('MAD', np.median(abs(x-q[2][:, None, :]), axis=1)),
                           ('峰峰值', np.ptp(x, axis=1)), ('去趋势RMS', np.sqrt((y*y).mean(1)))]:
            add('水平', name, key, value[:, j])
        for key, value in [('斜率', slope), ('变化率RMS', np.sqrt((dx*dx).mean(1))),
                           ('最大上升率', dx.max(1).clip(min=0)), ('最大下降率', (-dx.min(1)).clip(min=0))]:
            add('动态', name, key, value[:, j])
        add('动态', name, '最长恒值秒', (longest+1)/HZ)

    diff = x[:, :, 0] - x[:, :, 1]
    add('关系', 'K1−K2', '中位差', np.median(diff, axis=1))
    add('关系', 'K1−K2', '绝对差P95', np.quantile(abs(diff), .95, axis=1))
    add('关系', 'K1−K2', '斜率差', slope[:, 0]-slope[:, 1])
    add('关系', 'N_TC~负荷', '同负荷转速', q[2, :, 2])
    if size >= 8*HZ:
        # Half-second means suppress sample jitter; positive lag means the second signal follows.
        blocks = x[:, :size//8*8].reshape(count, -1, 8, 3).mean(2)
        d = np.diff(blocks, axis=1)
        for name, a, b in [('K1→K2', d[:, :, 0], d[:, :, 1]),
                           ('K1→N_TC', d[:, :, 0], d[:, :, 2]), ('K2→N_TC', d[:, :, 1], d[:, :, 2]),
                           ('双发均值→N_TC', d[:, :, :2].mean(2), d[:, :, 2])]:
            lags = [0, -1, 1, -2, 2, -3, 3, -4, 4]
            coefficients = np.stack([corr(a[:, :-k], b[:, k:]) if k > 0 else
                                     corr(a[:, -k:], b[:, :k]) if k < 0 else corr(a, b) for k in lags], axis=1)
            best = np.where(np.isfinite(coefficients), abs(coefficients), -1).argmax(1)
            peak = coefficients[np.arange(count), best]
            add('关系', name, '增量相关', coefficients[:, 0])
            add('关系', name, '峰值相关', peak)
            add('关系', name, '响应时滞秒', np.where(abs(peak) >= .4, np.array(lags)[best]/2, np.nan))

    if size != WIDTH:
        return out
    fft = np.fft.rfft(y*HANN[None, :, None], axis=1)
    power = abs(fft)**2 / (WIDTH*(HANN@HANN))
    power[:, 1:-1] *= 2
    energy = power[:, 1:].sum(1)
    ratio = divide(power[:, 1:], energy[:, None, :])
    entropy = -(ratio*np.log(np.maximum(ratio, 1e-300))).sum(1)/np.log(ratio.shape[1])
    for j, name in enumerate(TARGETS):
        add('频谱', name, '主频Hz', np.where(energy[:, j] > 1e-12, FREQ[1:][power[:, 1:, j].argmax(1)], np.nan))
        add('频谱', name, '谱熵', entropy[:, j])
        for band, mask in zip(BAND_NAMES, MASKS):
            p = power[:, mask, j].sum(1)
            add('频谱', name, band+'功率', p)
            add('频谱', name, band+'占比', divide(p, energy[:, j]))
    # At each current window end use four disjoint spectra over the previous 64 seconds.
    for name, a, b in [('K1→K2', fft[:, :, 0], fft[:, :, 1]),
                       ('双发均值→N_TC', fft[:, :, :2].mean(2), fft[:, :, 2])]:
        for band, mask in zip(BAND_NAMES, MASKS):
            values = np.full(count, np.nan)
            if count >= 13:
                indices = np.arange(12, count)[:, None] - np.array([0, 4, 8, 12])
                u, v = a[:, mask][indices], b[:, mask][indices]
                cross = (u*v.conj()).mean(1)
                weight = (abs(u)**2).mean(1)*(abs(v)**2).mean(1)
                values[12:] = divide((abs(cross)**2).sum(1), weight.sum(1))
            add('关系', name, band+'相干性', values)
    return out


def stage_values(x, phase):
    out = {'动态|阶段|持续秒': len(x)/HZ}
    if phase not in (*TRANSITIONS, AFTER):
        return out
    for j, name in enumerate(TARGETS):
        series = x[:, j]
        k = min(HZ, max(1, len(x)//4))
        start, end = np.median(series[:k]), np.median(series[-k:])
        shift = end-start
        for frac, label in [(.1, '起变秒'), (.5, '半幅秒')]:
            hit = np.flatnonzero((series-start)*np.sign(shift) >= abs(shift)*frac)
            out[f'动态|{name}|{label}'] = hit[0]/HZ if abs(shift) >= (100 if j == 2 else 1) and len(hit) else np.nan
    for key in ('起变秒', '半幅秒'):
        out[f'关系|K1→K2|{key}差'] = out[f'动态|K2|{key}']-out[f'动态|K1|{key}']
    return out


def extract(path):
    frame = pd.read_csv(path)
    time, gap = clock(frame)
    phase_spans = classify(path, frame, HZ)['phase']
    raw = frame[[*TARGETS, 'H_p']].to_numpy(dtype=float)
    valid = np.isfinite(raw).all(1) & (raw != 0).any(1)
    labels = np.full(len(raw), '', dtype=object)
    for span in phase_spans:
        if span['label'] in SELECTED_PHASES:
            labels[span['start']:span['end']+1] = span['label']
    breaks = np.r_[True, (labels[1:] != labels[:-1]) | (valid[1:] != valid[:-1]) | gap[1:], True]
    edges = np.flatnonzero(breaks)
    blocks, segments = [], []
    run = int(path.stem[-4:])
    for start, stop in zip(edges[:-1], edges[1:]):
        phase, n = labels[start], stop-start
        if not phase or not valid[start]:
            continue
        segments.append((run, phase, start, n/HZ))
        def table(starts, size, kind, features):
            end = starts+size-1
            meta = pd.DataFrame(dict(zip(KEYS, [run, phase, start, kind, starts, end, time[starts], time[end],
                (starts-start)//(10*HZ), np.floor(raw[end, 3]/2000) if phase in AIR_PHASES else 0,
                features.get('水平|K1|中位数', 0), features.get('水平|K2|中位数', 0)])), index=np.arange(len(starts)))
            blocks.append(pd.concat([meta, pd.DataFrame(features, index=meta.index)], axis=1))
        if n >= 2:
            size = min(n, WIDTH)
            starts = np.arange(start, stop-size+1, STEP)
            x = raw[starts[:, None]+np.arange(size), :3]
            table(starts, size, '窗' if size == WIDTH else '短段', feature_block(x))
        # A duration/right-end milestone requires both true boundaries, outside data gaps.
        complete = (start > 0 and stop < len(raw) and valid[start-1] and valid[stop]
                    and not gap[start] and not gap[stop])
        if phase in (*TRANSITIONS, PRE_HIGH, AFTER) and complete:
            table(np.array([start]), n, '整段', stage_values(raw[start:stop, :3], phase))
    return pd.concat(blocks, ignore_index=True), segments

