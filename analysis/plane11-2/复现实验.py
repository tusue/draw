"""在本机重跑两项 plane11 实验。"""
from pathlib import Path
import sys

OUT = Path(__file__).resolve().parent
sys.path.insert(0, str(OUT.parent / "plane11"))

from 轮次趋势 import main as trend
from 冷却器实验 import main as experiment


def trend_groups(source):
    groups = {}
    for group in ("whole", "broken"):
        for path in (source.parent / "plane11" / group).glob("*.csv"):
            if path.name in groups:
                raise ValueError(f"文件同时出现在两个目录中：{path.name}")
            groups[path.name] = group
    return groups


if __name__ == "__main__":
    source = OUT.parents[1] / "data" / "plane11-2"
    groups = trend_groups(source)
    trend(source, OUT / "逐轮特征", groups)
    experiment(source, OUT / "冷却器实验", groups)
