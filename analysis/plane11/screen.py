"""Offline cross-run screening for data/plane11/whole (NumPy only)."""
import csv
from pathlib import Path

import numpy as np


OUT = Path(__file__).resolve().parent
SOURCE = OUT.parents[1] / "data" / "plane11" / "whole"
WINDOW = 160  # 10 seconds at the verified sampling rate
SCALE = np.array([300, 3, 3, 150, 2, 2])


def read_run(path):
    with path.open(encoding="utf-8-sig") as stream:
        rows = csv.reader(stream)
        next(rows)
        rows = list(rows)
    time = np.array([sum(float(x) * s for x, s in zip(r[0].split(":"), (3600, 60, 1))) for r in rows])
    time -= time[0]
    data = np.array([r[1:] for r in rows], dtype=float)
    assert np.all((np.diff(time) > .0619) & (np.diff(time) < .0631))
    assert np.isfinite(data).all()
    zero = (data == 0).all(axis=1)
    if zero.any():
        changes = np.flatnonzero(np.diff(np.r_[False, zero, False])).reshape(-1, 2)
        print(path.stem[-4:], "all-zero intervals (seconds)", [(round(time[s], 1), round(time[e-1], 1)) for s,e in changes])
    n = len(time) // WINDOW * WINDOW
    blocks = data[:n].reshape(-1, WINDOW, 4)
    valid = ~zero[:n].reshape(-1, WINDOW).any(axis=1)
    centers = np.median(blocks, axis=1)
    cond = centers[:, [0, 2, 3]]
    features = np.column_stack([cond[1:], np.diff(cond, axis=0)]) / SCALE
    features[~(valid[:-1] & valid[1:])] = np.nan
    return features, centers[1:, 1], time[WINDOW:n:WINDOW], len(time)


def references(target, others):
    # One vote per independent file. Each feature must meet its tolerance.
    votes = []
    for features, speed, _, _ in others:
        diff = np.abs(target[:, None, :] - features[None, :, :])
        allowed = np.all(diff <= 1, axis=2)
        distance = np.where(allowed, np.sum(diff**2, axis=2), np.inf)
        best = np.argmin(distance, axis=1)
        votes.append(np.where(allowed.any(axis=1), speed[best], np.nan))
    return np.array(votes).T


def main():
    runs = {p.stem: read_run(p) for p in sorted(SOURCE.glob("*.csv"))}
    candidates = []
    with (OUT / "windows.csv").open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["文件","起始秒","窗口转速中位数","参照文件数","参照转速中位数","有符号偏差"])
        for name, (features, speed, time, _) in runs.items():
            votes = references(features, [v for k,v in runs.items() if k != name])
            residual = np.full(len(time), np.nan)
            for i, row in enumerate(votes):
                peers = row[np.isfinite(row)]
                ref = np.median(peers) if len(peers) >= 5 else np.nan
                residual[i] = speed[i] - ref
                writer.writerow([name, round(time[i],3), speed[i], len(peers), ref if np.isfinite(ref) else "", residual[i] if np.isfinite(ref) else ""])
            # Per-run strongest sustained same-direction deviation over 60 seconds.
            choices = []
            for i in range(len(time)-5):
                span = residual[i:i+6]
                if (span > 0).all() or (span < 0).all():
                    choices.append((abs(span.mean()), i, span.mean()))
            if choices:
                _, i, bias = max(choices)
                candidates.append((name, round(time[i],2),round(time[i+5]+10,2),round(bias,1),int(np.isfinite(votes[i:i+6]).sum(axis=1).min())))
    candidates.sort(key=lambda row: -abs(row[3]))
    with (OUT / "review.csv").open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["文件","起始秒","结束秒","60秒平均转速偏差","各窗口最少参照文件数"])
        writer.writerows(candidates)
    print("rows",sum(v[3] for v in runs.values()),"top",[(r[0][-4:],*r[1:]) for r in candidates[:5]])


if __name__ == "__main__":
    main()
