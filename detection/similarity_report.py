"""Render phase comparisons as an offline HTML report."""

from html import escape
from statistics import mean, pstdev


def standardized(values):
    deviation = pstdev(values)
    if deviation == 0:
        return [0.0] * len(values)
    center = mean(values)
    return [(value - center) / deviation for value in values]


def waveform(channel, candidate, reference, correlation, first="N_TC"):
    candidate = standardized(candidate)
    reference = standardized(reference)
    low = min(min(candidate), min(reference))
    high = max(max(candidate), max(reference))
    span = high - low
    score = "无法计算（有恒定信号）" if correlation is None else f"r = {correlation:+.3f}"

    def points(values):
        coordinates = []
        for index, value in enumerate(values):
            x = 8 + 584 * index / (len(values) - 1)
            y = 55 if span == 0 else 100 - 90 * ((value - low) / span)
            coordinates.append(f"{x:.2f},{y:.2f}")
        return " ".join(coordinates)

    return f"""
      <figure aria-label="{first} 与 {channel} 的标准化波形">
        <figcaption>{first} 与 {channel} <span>{score}</span></figcaption>
        <svg viewBox="0 0 600 110" role="img" aria-label="{first} 与 {channel} 随阶段进度变化">
          <path d="M8 10H592 M8 55H592 M8 100H592" class="grid"/>
          <polyline points="{points(reference)}" class="reference"/>
          <polyline points="{points(candidate)}" class="candidate"/>
        </svg>
        <div class="axis"><span>0%</span><span>阶段进度</span><span>100%</span></div>
      </figure>
    """


def write_report(path, results, comparisons, source_name, lag, demo_windows):
    sections = []
    for phase, result in results.items():
        start, end = result["window_seconds"]
        curves = comparisons[phase]
        charts = "".join(
            waveform(channel, curves["N_TC"], curves[channel], score)
            for channel, score in result["pearson_r"].items()
        )
        charts += waveform("K2", curves["K1"], curves["K2"], result["k1_k2_pearson_r"], "K1")
        ratios = "，".join(
            f"{pair} = {value:.4g}" if value is not None else f"{pair} 无有效值"
            for pair, value in result["median_ratio"].items()
        )
        sections.append(f"""
        <section>
          <h2>{phase}</h2>
          <p>{start:g}–{end:g} 秒</p>
          <p>逐点比值中位数（跳过零分母） · {ratios}</p>
          {charts}
        </section>
        """)
    notice = (
        "<p><strong>流程验证窗口</strong> · 这两个时间窗的实际阶段归属尚未确认。</p>"
        if demo_windows else ""
    )
    path.write_text(f"""<!doctype html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>两阶段相似度</title>
<style>
  :root {{ color-scheme: light dark; --candidate: light-dark(#086e91, #66c7e8);
           --reference: light-dark(#a85020, #f4ad75); }}
  body {{ margin: 0 auto; max-width: 78rem; padding: 1.5rem; font-family: system-ui, sans-serif; }}
  h1, h2 {{ margin: 0; }}
  p {{ margin: .55rem 0; }}
  main {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(min(100%, 28rem), 1fr)); gap: 2rem; }}
  section {{ min-width: 0; border-top: 1px solid GrayText; padding-top: 1rem; }}
  figure {{ margin: 1.15rem 0; }}
  figcaption {{ font-weight: 600; }}
  figcaption span, .axis {{ color: GrayText; font-weight: normal; }}
  .axis {{ display: flex; justify-content: space-between; }}
  svg {{ display: block; width: 100%; }}
  svg path, svg polyline {{ fill: none; vector-effect: non-scaling-stroke; }}
  .grid {{ stroke: GrayText; opacity: .35; }}
  .candidate {{ stroke: var(--candidate); stroke-width: 2; stroke-dasharray: 5 4; }}
  .reference {{ stroke: var(--reference); stroke-width: 2; }}
  .legend {{ display: flex; flex-wrap: wrap; gap: 1rem; margin: 1rem 0; overflow-wrap: anywhere; }}
  .legend span::before {{ content: ""; display: inline-block; width: 1.5rem;
                           margin-right: .4rem; vertical-align: middle; border-top: 2px solid; }}
  .legend .candidate-key::before {{ color: var(--candidate); border-top-style: dashed; }}
  .legend .reference-key::before {{ color: var(--reference); }}
</style>
</head>
<body>
<h1>同一文件的信号相似度</h1>
{notice}
<p>文件 · {escape(source_name)}</p>
<p>K1、K2 取 t，N_TC 取 t + {lag:g} 秒。时间窗以各文件的首条记录为零点。</p>
<p>图中为各信号的标准化值。Pearson r 越接近 +1，走势越同向，越接近 −1，走势越反向。</p>
<div class="legend">
  <span class="candidate-key">标题中第一路信号</span>
  <span class="reference-key">标题中第二路信号</span>
</div>
<main>{''.join(sections)}</main>
</body>
</html>
""", encoding="utf-8")
