"""Local operating phases for the plane11 simulation recordings."""
import re
from pathlib import Path

import numpy as np
import pandas as pd

HEALTH_PHASES = (
    '顺序启动', '起飞前热身', '空中爬升', '空中高度平稳',
    '空中下降', '空中缓降', '停机前待机', '共同停机降速',
)


def segments(labels, times, rate):
    edges = np.r_[0, np.flatnonzero(labels[1:] != labels[:-1]) + 1, len(labels)]
    return [
        dict(label=str(labels[a]), start=int(a), end=int(b) - 1,
             first=str(times[a]), last=str(times[b - 1]), seconds=round((b - a) / rate, 2))
        for a, b in zip(edges[:-1], edges[1:]) if labels[a]
    ]


def ground_phases(rpm, hz, joint_shutdown):
    """Use sustained departures from each engine's low plateau within a ground-only overlap."""
    idle = np.quantile(rpm, 0.10, axis=0)
    rise = (rpm - idle).max(axis=1)
    excursions = sustained(rise >= 3, 5 * hz)
    if not excursions:
        return '停机前待机' if joint_shutdown else '起飞前热身'

    labels = np.full(len(rpm), '地面转速调整', dtype=object)
    first, last = excursions[0][0], excursions[-1][1]
    low_before = np.flatnonzero(rise[:first] <= 1)
    labels[:low_before[-1] + 1 if len(low_before) else 0] = '起飞前热身'
    if joint_shutdown:
        # Keep all intervening low plateaus inside the adjustment phase.
        above_idle = np.flatnonzero(rise[last:] > 1)
        settled = last + above_idle[-1] + 1 if len(above_idle) else last
        if len(rpm) - settled >= 10 * hz:
            labels[settled:] = '停机前待机'
    return labels


def flight_phases(h, valid, hz, begin, stop, filtered_rpm, joint_shutdown):
    """Use separate departure and arrival elevations, then classify the airborne interval."""
    altitude = np.full(len(h), '', dtype=object)
    section = pd.Series(np.where(valid[begin:stop], h[begin:stop], np.nan))
    smooth = section.rolling(2 * hz + 1, center=True, min_periods=hz).median().to_numpy()
    departure = np.nanmedian(smooth[:15 * hz])
    arrival = np.nanmedian(smooth[-15 * hz:])
    # Require a sustained excursion before tracing each crossing back to the ground band.
    high = smooth > max(departure, arrival) + 100
    edges = np.flatnonzero(np.diff(np.r_[False, high, False]))
    excursions = [(a, b) for a, b in zip(edges[::2], edges[1::2]) if b - a >= 10 * hz]
    if not excursions:
        altitude[begin:stop] = ground_phases(filtered_rpm, hz, joint_shutdown)
    else:
        first, last = excursions[0][0], excursions[-1][1]
        before = np.flatnonzero(smooth[:first] <= departure + 20)
        after = np.flatnonzero(smooth[last:] <= arrival + 20)
        lift = begin + (before[-1] + 1 if len(before) else first)
        land = begin + (last + after[0] if len(after) else last)
        altitude[begin:lift] = '起飞前热身'
        altitude[land:stop] = '停机前待机'
        for a in range(lift, land, 10 * hz):
            b = min(a + 10 * hz, land)
            # Use a full trailing window for the last partial interval when possible.
            left_edge = max(lift, b - 10 * hz)
            dh = smooth[b - begin - 1] - smooth[left_edge - begin]
            if not np.isfinite(dh):
                label = '观测不足'
            elif dh >= 50:
                label = '空中爬升'
            elif dh <= -50:
                label = '空中下降'
            else:
                label = '空中高度平稳'
                mid = (a + b - 1) // 2
                radius = 30 * hz
                if mid - radius >= lift and mid + radius < land:
                    early, center, late = smooth[np.array([mid - radius, mid, mid + radius]) - begin]
                    # Confirm a sustained direction in both halves and in the current short window.
                    if late - early >= 50 and early < center < late and dh > 0:
                        label = '空中缓爬'
                    elif early - late >= 50 and early > center > late and dh < 0:
                        label = '空中缓降'
            altitude[a:b] = label
    altitude[begin:stop][~valid[begin:stop]] = '无有效读数'
    return altitude


def sustained(mask, hz):
    edges = np.flatnonzero(np.diff(np.r_[False, mask, False]))
    return [(a, b) for a, b in zip(edges[::2], edges[1::2]) if b - a >= hz]


def engine_cycles(values, valid, hz):
    """Within each continuous rotation, distinguish start, established run, and coast-down."""
    cycles = []
    for a, b in sustained(valid & (values > 0), hz):
        runs = sustained(values[a:b] >= 65, hz)
        if runs:
            cycles.append((a, a + runs[0][0], a + runs[-1][1], b))
    return cycles


def classify(path: Path, frame, rate, *, allow_other_names=False):
    match = re.fullmatch(r'synth_plane11_\d{8}_\d{6}_(\d{4})\.(?:csv|txt)', path.name, re.I)
    if not match and not allow_other_names:
        return None
    if not rate or not {'T', 'H_p', 'K1', 'K2', 'N_TC'} <= set(frame):
        return {'notice': '缺少工况划分所需的时间或测量列。'}
    h, left, right, cooler = frame[['H_p', 'K1', 'K2', 'N_TC']].apply(pd.to_numeric, errors='coerce').to_numpy().T
    times = frame['T'].to_numpy()
    n = len(times)
    hz = max(1, round(rate))
    if n < hz:
        return {'notice': '记录过短，无法识别启停过程。'}
    valid = np.isfinite([h, left, right, cooler]).all(axis=0) & ((h != 0) | (left != 0) | (right != 0) | (cooler != 0))
    lcycles = engine_cycles(left, valid, hz)
    rcycles = engine_cycles(right, valid, hz)
    phase = np.full(n, '启动前 · N_TC 低位', dtype=object)
    cycles = lcycles + rcycles
    first_start = min((cycle[0] for cycle in cycles), default=n)
    if cycles:
        phase[max(cycle[3] for cycle in cycles):] = '停机后'
    else:
        phase[:] = '未建立运行 · N_TC 低位'
    for a, b in sustained(valid & (cooler > 20000), hz):
        if cycles:
            phase[a:min(b, first_start)] = '启动前 · N_TC 高转速'
        else:
            phase[a:b] = '未建立运行 · N_TC 高转速'

    running = []
    for name, values, side_cycles in [('K1', left, lcycles), ('K2', right, rcycles)]:
        active = np.zeros(n, dtype=bool)
        if not cycles:
            for a, b in sustained(valid & (values > 0), hz):
                phase[a:b] = name + '低速转动'
        for start, begin, stop, end in side_cycles:
            phase[start:begin] = name + '启动'
            phase[stop:end] = name + '停机降速'
            active[begin:stop] = True
        running.append(active)
    left_run, right_run = running
    phase[left_run & ~right_run] = 'K1单发运行'
    phase[right_run & ~left_run] = 'K2单发运行'

    # Coalesce genuinely overlapping starts; a long solo run stays visible between starts.
    # Joint shutdown also requires closely spaced exits from established running.
    for la, lb, lc, ld in lcycles:
        for ra, rb, rc, rd in rcycles:
            if max(la, ra) < min(lb, rb):
                phase[min(la, ra):max(lb, rb)] = '顺序启动'
            if max(lb, rb) < min(lc, rc) and abs(lc - rc) <= 2 * hz:
                phase[min(lc, rc):max(ld, rd)] = '共同停机降速'
    phase[~valid] = '无有效读数'
    altitude = np.full(n, '', dtype=object)
    speed = np.full(n, '', dtype=object)
    for begin, stop in sustained(left_run & right_run, 1):
        rpm = pd.DataFrame({'left': left[begin:stop], 'right': right[begin:stop]})
        rpm.loc[~valid[begin:stop]] = np.nan
        filtered = rpm.rolling(5, center=True, min_periods=3).median().to_numpy()
        joint_shutdown = stop < n and phase[stop] == '共同停机降速'
        altitude[begin:stop] = flight_phases(h, valid, hz, begin, stop, filtered, joint_shutdown)[begin:stop]
        phase[begin:stop] = altitude[begin:stop]
        for a in range(begin, stop, hz * 5):
            b = min(a + hz * 5, stop)
            if not valid[a:b].all() or b - a < hz * 2:
                speed[a:b] = '观测不足'
                continue
            window = filtered[a - begin:b - begin]
            dl, dr = np.round(np.median(window[-hz:], axis=0) - np.median(window[:hz], axis=0), 6)
            if min(dl, dr) >= 1:
                label = '共同升速'
            elif max(dl, dr) <= -1:
                label = '共同降速'
            elif max(abs(dl), abs(dr)) < 1:
                excursion = np.ptp(window, axis=0).max()
                label = '窗内转速波动' if excursion >= 2 else '转速平稳'
            else:
                label = '两侧变化不一致'
            speed[a:b] = label
    result = {key: segments(labels, times, rate) for key, labels in
              [('phase', phase), ('altitude', altitude), ('speed', speed)]}
    altitude_trends = {'空中爬升', '空中下降', '空中缓爬', '空中缓降'}
    for layer in ('phase', 'altitude'):
        for span in result[layer]:
            if span['label'] not in altitude_trends:
                continue
            start, stop = span['start'], span['end'] + 1
            limit = 300 if (stop - start) / rate < 30 else 200
            if np.ptp(h[start:stop]) < limit:
                span['label'] = '空中高度平稳'
    result['injected'] = bool(match and match[1] in {'0016', '0031'})
    return result
