"""Local descriptive features; original units, one vote per run in summaries."""
import csv
from pathlib import Path

import numpy as np

OUT = Path(__file__).resolve().parent
SOURCE = OUT.parents[1] / "data" / "plane11" / "whole"


def save(name, rows):
    with (OUT / name).open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        for row in rows:
            writer.writerow({k: round(v, 5) if isinstance(v, float) else v for k, v in row.items()})


def main():
    runs, conditions, windows = [], [], []
    for path in sorted(SOURCE.glob("*.csv")):
        data = np.loadtxt(path, encoding="utf-8-sig", delimiter=",", skiprows=1, usecols=(1, 2, 3, 4))
        assert np.isfinite(data).all()
        valid = (data != 0).any(axis=1)
        h, n, left, right = data[valid].T
        row = {"文件": path.stem, "总点数": len(data), "全零点数": int((~valid).sum())}
        for label, x in zip(["高度", "冷却器转速", "K1", "K2"], [h, n, left, right]):
            row[label+"均值"] = x.mean()
            row[label+"标准差"] = x.std()
            for pct in (5, 25, 50, 75, 95):
                row[f"{label}P{pct}"] = np.percentile(x, pct)
        row["左右发绝对差P95"] = np.percentile(abs(left-right), 95)
        row["K1与K2相关系数"] = np.corrcoef(left, right)[0, 1]
        row["冷却器与K1相关系数"] = np.corrcoef(n, left)[0, 1]
        blocks = data[:len(data)//160*160].reshape(-1, 160, 4)
        ok = (blocks != 0).any(axis=2).all(axis=1)
        t = np.flatnonzero(ok)*10
        blocks = blocks[ok]
        speed = blocks[:, :, 1]
        med = np.median(blocks, axis=1)
        q25, q75 = np.percentile(speed, [25, 75], axis=1)
        sd = speed.std(axis=1)
        # The centers of the first and last one-second segments are 9 s apart.
        slope = (np.median(speed[:, -16:], axis=1)-np.median(speed[:, :16], axis=1))/9
        row["窗内标准差中位数"] = np.median(sd)
        row["窗内标准差P95"] = np.percentile(sd, 95)
        row["窗内绝对斜率P95"] = np.percentile(abs(slope), 95)
        runs.append(row)
        for i, start in enumerate(t):
            windows.append(dict(zip(["文件","相对起始秒","高度中位数","K1中位数","K2中位数","转速中位数","转速四分位距","转速标准差","转速斜率每秒"],
                                    [path.stem,start,med[i,0],med[i,2],med[i,3],med[i,1],q75[i]-q25[i],sd[i],slope[i]])))
        masks = [("双发均小于3", (left<3)&(right<3)),
                 ("双发均在80至90且高度5000至7000", (left>=80)&(right>=80)&(left<90)&(right<90)&(h>=5000)&(h<7000))]
        for label, mask in masks:
            x = n[mask]
            conditions.append({"文件":path.stem,"工况":label,"样本数":len(x),"累计秒约":len(x)/16,
                               "转速P10":np.percentile(x,10) if len(x) else "",
                               "转速中位数":np.median(x) if len(x) else "",
                               "转速P90":np.percentile(x,90) if len(x) else "",
                               "转速大于60000占比":(x>60000).mean() if len(x) else ""})
    save("整条曲线特征.csv", runs)
    save("工况特征.csv", conditions)
    save("10秒窗口特征.csv", windows)


if __name__ == "__main__":
    main()
