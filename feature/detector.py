"""Train and replay a phase-specific N_TC, K1, K2 flight detector."""
import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "draw"), str(ROOT / "analysis/plane11")]
from phase_features import HZ, STEP, WIDTH, SELECTED_PHASES, TRANSITIONS, classify, clock

DEFAULT = ROOT / "feature/results"
FEATURES = ["NTC水平", "NTC波动", "NTC变化率", "K1残差", "K2残差",
            "K1绝对残差P90", "K2绝对残差P90", "两路残差差异", "NTC越界量"]


def read_flight(path):
    frame = pd.read_csv(path, usecols=["T", "H_p", "N_TC", "K1", "K2"])
    if len(frame) < HZ:
        raise ValueError("记录过短")
    time, gap = clock(frame)
    spans = classify(path, frame, HZ, allow_other_names=True)["phase"]
    raw = frame[["N_TC", "K1", "K2", "H_p"]].to_numpy(dtype=float)
    valid = np.isfinite(raw).all(1) & (raw != 0).any(1)
    groups = {}
    for span in spans:
        phase = span["label"]
        if phase not in SELECTED_PHASES:
            continue
        a, b = span["start"], span["end"] + 1
        cuts = np.r_[a, a + 1 + np.flatnonzero(gap[a+1:b] | (valid[a+1:b] != valid[a:b-1])), b]
        for lo, hi in zip(cuts[:-1], cuts[1:]):
            size = hi-lo if phase in TRANSITIONS else WIDTH
            if not valid[lo] or size < 2 or size > hi-lo:
                continue
            starts = np.arange(lo, hi-size+1, STEP)
            groups.setdefault(phase, []).append((raw[lo:hi, :3], starts-lo, size,
                                                  time[starts], time[starts+size-1]))
    return groups


def flight_curve(parts):
    raw = np.concatenate([p[0] for p in parts])
    edges = np.unique(np.quantile(raw[:, 0], np.linspace(0, 1, 17)))
    bins = np.searchsorted(edges[1:-1], raw[:, 0])
    points = np.array([np.median(raw[bins == i], axis=0) for i in np.unique(bins)])
    return points, raw[:, 0].min(), raw[:, 0].max()


def combine(curves):
    grid = np.unique(np.concatenate([c[:, 0] for c, _, _ in curves]))
    values = []
    for col in (1, 2):
        stack = [np.where((grid >= lo) & (grid <= hi), np.interp(grid, c[:, 0], c[:, col]), np.nan)
                 for c, lo, hi in curves]
        values.append(np.nanmedian(stack, axis=0))
    return dict(grid=grid.tolist(), curves=np.array(values).tolist(),
                bounds=[min(c[1] for c in curves), max(c[2] for c in curves)])


def extract(parts, model):
    blocks, times = [], []
    lo, hi = model["bounds"]
    for raw, starts, size, first, last in parts:
        x = raw[:, 0]
        residual = [raw[:, j+1] - np.interp(x, model["grid"], curve)
                    for j, curve in enumerate(model["curves"])]
        def windows(series):
            return np.lib.stride_tricks.sliding_window_view(series, size)[starts]
        ntc, r1, r2 = map(windows, [x, *residual])
        blocks.append(np.column_stack([
            np.median(ntc, axis=1), ntc.std(1), np.abs(np.diff(ntc, axis=1)).mean(1)*HZ,
            np.median(r1, axis=1), np.median(r2, axis=1),
            np.quantile(abs(r1), .9, axis=1), np.quantile(abs(r2), .9, axis=1),
            np.median(abs(r1-r2), axis=1), np.maximum.reduce([
                lo-ntc.min(1), ntc.max(1)-hi, np.zeros(len(starts))])]))
        times.append(np.column_stack([first, last]))
    return np.vstack(blocks), np.vstack(times)


def fit(flights, curves):
    model = {}
    for phase in SELECTED_PHASES:
        paths = [p for p in flights if phase in flights[p]]
        if not paths:
            continue
        ref = combine([curves[p][phase] for p in paths])
        arrays = [extract(flights[p][phase], ref)[0] for p in paths]
        # Equal-weight flights: summarize each flight before pooling.
        center = np.median([np.median(a, axis=0) for a in arrays], axis=0)
        mad = np.median([np.median(abs(a-center), axis=0) for a in arrays], axis=0)
        iqr = np.median([np.quantile(a,.75,axis=0)-np.quantile(a,.25,axis=0)
                         for a in arrays], axis=0)
        ref.update(center=center.tolist(), scale=np.where(mad>0, 1.4826*mad, iqr/1.349).tolist())
        model[phase] = ref
    return model


def score(path, flight, model):
    rows, scores = [], {}
    for phase, parts in flight.items():
        if phase not in model:
            continue
        ref = model[phase]
        features, times = extract(parts, ref)
        delta = abs(features-ref["center"])
        scale = np.asarray(ref["scale"])
        z = np.divide(delta, scale, out=(delta>0).astype(float), where=scale>0)
        best = z.argmax(1)
        vals = z.max(1)
        scores[phase] = float(np.quantile(vals,.95))
        rows.extend((path.name, phase, *t, v, FEATURES[i]) for t,v,i in zip(times,vals,best))
    phase = max(scores, key=scores.get) if scores else ""
    return dict(file=path.name, score=scores.get(phase), phase=phase,
                windows=len(rows), phase_count=len(scores),
                missing_reference="|".join(sorted(flight.keys()-model.keys()))), rows


def inputs(path):
    files = [path] if path.is_file() else sorted(path.glob("*.csv"))
    if not files:
        raise ValueError(f"未找到 CSV: {path}")
    return files


def replay(paths, model):
    results, details = [], []
    for p in paths:
        try:
            result, rows = score(p, read_flight(p), model)
            details.extend(rows)
        except (ValueError, KeyError, OSError) as exc:
            result = dict(file=p.name, score=None, error=str(exc))
        results.append(result)
    return results, details


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    subs = cli.add_subparsers(dest="action", required=True)
    train = subs.add_parser("train")
    train.add_argument("--normal", type=Path, default=ROOT/"data/normal")
    train.add_argument("--abnormal", type=Path, default=ROOT/"data/abnormal")
    pred = subs.add_parser("predict")
    pred.add_argument("input", type=Path)
    pred.add_argument("--model", type=Path, default=DEFAULT/"model.json")
    for sub in (train,pred):
        sub.add_argument("--out", type=Path, default=DEFAULT)
    args = cli.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    if args.action == "train":
        flights = {p:read_flight(p) for p in inputs(args.normal)}
        if len(flights)<2 or not all(flights.values()):
            cli.error("至少需要两个含有效工况的正常航次，请检查正常目录")
        curves = {p:{k:flight_curve(v) for k,v in f.items()} for p,f in flights.items()}
        results, details = [], []
        for p, flight in flights.items():
            ref = fit({q:f for q,f in flights.items() if q != p}, curves)
            result, rows = score(p, flight, ref)
            result["label"] = "normal"
            results.append(result)
            details.extend(rows)
        values = [r["score"] for r in results if r["score"] is not None]
        if len(values)<2:
            cli.error("留一验证缺少可比较的正常航次")
        threshold = float(np.quantile(values,.95))
        model = fit(flights, curves)
        abnormal, rows = replay(inputs(args.abnormal), model)
        for result in abnormal:
            result["label"] = "abnormal"
        results.extend(abnormal)
        details.extend(rows)
        dest = args.out/"model.json"
        tmp = dest.with_suffix(".tmp")
        tmp.write_text(json.dumps(dict(phases=model,threshold=threshold),ensure_ascii=False,
                                  allow_nan=False), encoding="utf8")
        os.replace(tmp,dest)
    else:
        saved = json.loads(args.model.read_text(encoding="utf8"))
        threshold = saved["threshold"]
        results, details = replay(inputs(args.input), saved["phases"])
    for r in results:
        r["status"] = "无法评估" if r["score"] is None else ("异常" if r["score"]>threshold else "正常")
    pd.DataFrame(results).to_csv(args.out/f"{args.action}_flights.csv",index=False,encoding="utf-8-sig")
    pd.DataFrame(details,columns=["file","phase","start_sec","end_sec","score","feature"]).to_csv(
        args.out/f"{args.action}_windows.csv",index=False,encoding="utf-8-sig")
    print(pd.DataFrame(results).groupby(["label","status"] if args.action=="train" else ["status"]).size())


if __name__ == "__main__":
    main()
