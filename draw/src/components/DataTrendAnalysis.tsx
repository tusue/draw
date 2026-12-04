import { useEffect, useRef, useState } from 'react';
import { Alert, Button, Card, Collapse, Empty, Input, Select, Space, Spin, Tag, Typography } from 'antd';
import { useQuery } from '@tanstack/react-query';
import Plot from './AxisPlot';
import { conditionColors, monitorColors, speedBandColors, type MonitorConditions, type DetailLayer, type Conditions } from './conditions';
import { useDataSeries } from '../hooks/useData';
import { filteredSeriesQuery } from '../hooks/dataQueries';
import FilterConfigPanel from './FilterConfigPanel';
import type { ReactNode } from 'react';
import type { XKind } from '../types';
import type { FilteredDataSeries } from '../api/data';

import { createTrendSettings } from './trendSettings';
import type { TrendSettings } from './trendSettings';

const colors = ['#1677ff', '#d4380d', '#389e0d', '#722ed1', '#08979c', '#c41d7f', '#d48806', '#0958d9', '#7cb305', '#531dab'];

type TrendTrace = FilteredDataSeries['series'][number];
const traceKey = ({column, comparison_id}: TrendTrace) => JSON.stringify([column, comparison_id]);

// Plotly.react does not reliably re-autorange on in-place updates.
function computeYRange(series: Pick<TrendTrace, 'y'>[], padded = true): [number, number] | undefined {
  let lo = Infinity, hi = -Infinity;
  for (const item of series) {
    for (const value of item.y) {
      if (value === null || !Number.isFinite(value)) continue;
      if (value < lo) lo = value;
      if (value > hi) hi = value;
    }
  }
  if (!Number.isFinite(lo) || !Number.isFinite(hi)) return undefined;
  if (!padded) return [lo, hi];
  const pad = lo === hi ? Math.max(1, Math.abs(lo) * 0.01) : (hi - lo) * 0.05;
  return [lo - pad, hi + pad];
}

export default function DataTrendAnalysis({dataFileId, dataDir, columns, numericColumns, timeColumn, onColumnsChange, active = true, settings, onSettingsChange, axisExtra, sampleRateHz, conditions}: {
  dataFileId: number; dataDir?: string; columns: string[]; numericColumns: string[]; timeColumn?: string;
  onColumnsChange: (columns: string[]) => void; active?: boolean;
  settings?: TrendSettings; onSettingsChange?: (settings: TrendSettings) => void; axisExtra?: ReactNode;
  sampleRateHz?: number; conditions?: Conditions | null;
}) {
  const [drawStride, setDrawStride] = useState(() => {
    try { return Number(sessionStorage.getItem('draw.sampleStride')) || 4; } catch { return 4; }
  });
  const [localSettings, setLocalSettings] = useState(createTrendSettings);
  const [layer, setLayer] = useState<DetailLayer | 'monitor' | 'ten' | 'off'>(() =>
    new URLSearchParams(window.location.search).get('layer') === 'ten' ? 'ten' : 'phase');
  const [showBands, setShowBands] = useState(true);
  const [eventIndex, setEventIndex] = useState<number>();
  const [focusIndex, setFocusIndex] = useState<number>();
  const detail = conditions && !('notice' in conditions) ? conditions : undefined;
  const detectionLayer = layer === 'ten' || layer === 'monitor';
  const monitorQuery = useQuery({
    queryKey: ['plane11-monitoring', layer, dataDir, dataFileId],
    enabled: active && detectionLayer && !!detail,
    queryFn: async ({signal}): Promise<MonitorConditions | null> => {
      const params = dataDir === undefined ? '' : '?data_dir=' + encodeURIComponent(dataDir);
      const response = await fetch(`/api/data/files/${dataFileId}/${layer === 'ten' ? 'detection' : 'monitoring'}${params}`, {signal});
      if (!response.ok) throw new Error('预警回放加载失败');
      return response.json();
    },
  });
  const monitor = detectionLayer ? monitorQuery.data : undefined;
  const spans = detectionLayer ? (monitor && !('notice' in monitor) ? monitor.phase : undefined)
    : layer === 'off' ? undefined : detail?.[layer];
  const speedBand = layer === 'phase' ? detail?.speed : undefined;
  const palette = layer === 'monitor' ? monitorColors : conditionColors;
  const monitoring = monitor && !('notice' in monitor) ? monitor.monitoring : undefined;
  const replay = monitoring && !('notice' in monitoring) ? monitoring : undefined;
  const event = eventIndex === undefined ? undefined : replay?.events[eventIndex];
  const focus = event ? {label:event.kind, start:Math.max(0,event.row-16*(event.first-event.start+10)),
    end:event.row+16*(event.end-event.first+10), first:'', last:'', seconds:0}
    : focusIndex === undefined ? undefined : spans?.[focusIndex];
  const current = settings ?? localSettings;
  const { filterConfig, name, comparisons } = current;
  const change = (patch: Partial<TrendSettings>) => {
    const next = { ...current, ...patch };
    if (onSettingsChange) onSettingsChange(next); else setLocalSettings(next);
  };
  // Prefill the frequency-filter rate from the data so "16 Hz" doesn't have to be typed by hand.
  // Remember which value we filled ourselves, so switching to a file with another rate updates it
  // while a rate the user typed by hand is left alone.
  const autoRate = useRef<number | null>(null);
  useEffect(() => {
    if (!sampleRateHz) return;
    const config = current.filterConfig;
    if (config.sample_rate_hz != null && config.sample_rate_hz !== autoRate.current) return;
    autoRate.current = sampleRateHz;
    if (config.sample_rate_hz !== sampleRateHz) change({ filterConfig: { ...config, sample_rate_hz: sampleRateHz } });
  }, [dataFileId, sampleRateHz]);
  const {data: raw, isLoading, error: rawError} = useDataSeries(dataFileId, columns, timeColumn, active, dataDir);
  const filtering = useQuery({
    ...filteredSeriesQuery(dataFileId, columns, timeColumn, comparisons, false, dataDir),
    enabled: active && columns.length > 0 && comparisons.length > 0,
    retry: false,
  });
  const result = comparisons.length ? filtering.data : undefined;
  const filteringPending = comparisons.length > 0 && filtering.isFetching;
  const addComparison = () => {
    const config = structuredClone(filterConfig);
    if (config.sample_rate_hz == null && sampleRateHz) config.sample_rate_hz = sampleRateHz;
    const next = [...comparisons, {id: crypto.randomUUID(), name: name.trim(), filter_config: config}];
    change({ comparisons: next, name: `滤波方案 ${next.length + 1}` });
  };
  const series: TrendTrace[] = result?.series ?? raw?.series.map(item => ({...item, comparison_id: null, comparison_name: '原始数据'})) ?? [];
  const hiddenSeries = current.hiddenSeries ?? [];
  const isHidden = (item: TrendTrace) => current.traceVisibility?.[traceKey(item)] === false
    || (current.traceVisibility?.[traceKey(item)] === undefined && hiddenSeries.includes(item.comparison_id ?? 'raw'));
  const toggleSeries = (item: TrendTrace) => change({
    traceVisibility: {...current.traceVisibility, [traceKey(item)]: isHidden(item)},
  });
  const removeComparison = (id: string) => change({
    comparisons: comparisons.filter(item => item.id !== id),
    hiddenSeries: hiddenSeries.filter(value => value !== id),
    traceVisibility: Object.fromEntries(Object.entries(current.traceVisibility ?? {}).filter(([key]) => JSON.parse(key)[1] !== id)),
  });
  const axisColumns = columns.filter(column => series.some(item => item.column === column));
  const traceLabel = (item: TrendTrace) => `${item.column} · ${item.comparison_name}`;
  const traceColor = (item: TrendTrace) => {
    const variant = item.comparison_id === null ? 0 : comparisons.findIndex(value => value.id === item.comparison_id) + 1;
    return colors[(variant + axisColumns.indexOf(item.column) * 3) % colors.length];
  };
  const alignZero = axisColumns.length > 1;
  // Use all plotted traces to keep the shared zero position stable when a curve is hidden.
  const shownBands = (column: string) => {
    const band = showBands && replay?.bands[column];
    return band ? [{y:band.low}, {y:band.high}] : [];
  };
  const bounds = alignZero ? computeYRange([...series, ...axisColumns.flatMap(shownBands)], false) : undefined;
  const zeroPosition = bounds && bounds[0] < 0 ? (bounds[1] > 0 ? 0.5 : 1) : 0;
  const yAxes = Object.fromEntries(axisColumns.map((column, index) => {
    const columnSeries = series.filter(item => item.column === column);
    let range = computeYRange([...columnSeries.filter(item => !isHidden(item)), ...shownBands(column)]);
    if (alignZero) {
      const [lo, hi] = range ?? computeYRange(columnSeries) ?? [-1, 1];
      if (zeroPosition === 0) range = [0, hi > 0 ? hi : 1];
      else if (zeroPosition === 1) range = [lo < 0 ? lo : -1, 0];
      else {
        const extent = Math.max(-lo, hi);
        range = [-extent, extent];
      }
    }
    return [index === 0 ? 'yaxis' : `yaxis${index + 1}`, {
      title: {text: column, standoff: 2, font: {size: 12, color: colors[index * 3 % colors.length]}},
      tickfont: {size: 11, color: colors[index * 3 % colors.length]},
      automargin: true,
      fixedrange: alignZero,
      showgrid: index === 0,
      zeroline: index === 0,
      ...(index > 0 ? {overlaying: 'y', anchor: 'free', autoshift: true, side: index % 2 ? 'right' : 'left'} : {}),
      ...(range ? {autorange: false, range} : {autorange: true}),
      uirevision: JSON.stringify([dataFileId, column, range]),
    }];
  }));
  const indices = (result ?? raw)?.indices ?? [];
  const positions = drawStride === 1 ? undefined : indices.flatMap((_, i) =>
    i % drawStride === 0 || i === indices.length - 1 ? [i] : []);
  const drawRows = positions?.map(i => indices[i]) ?? indices;
  const plotData: React.ComponentProps<typeof Plot>['data'] = series.map(item => {
    const axisIndex = axisColumns.indexOf(item.column);
    const original = item.comparison_id === null;
    return {x: positions?.map(i => item.x[i]) ?? item.x, y: positions?.map(i => item.y[i]) ?? item.y, sourceRows: drawRows, type: 'scatter', mode: 'lines',
      name: traceLabel(item), yaxis: axisIndex > 0 ? `y${axisIndex + 1}` : 'y',
      visible: isHidden(item) ? 'legendonly' : true,
      line: {color: traceColor(item), width: original ? 1.3 : 2, dash: original ? 'dot' : 'solid', simplify: false}};
  });
  const visibleTraces = plotData.filter(trace => trace.visible === true);
  const hoverTrace = visibleTraces.find(trace => trace.y?.some(value => Number.isFinite(value)));
  if (spans?.length && hoverTrace) {
    const hoverY = hoverTrace.y?.find(value => Number.isFinite(value));
    let spanIndex = 0;
    const labels = drawRows.map(index => {
      while (spanIndex < spans.length && spans[spanIndex].end < index) spanIndex++;
      const span = spans[spanIndex];
      return span && span.start <= index ? span.label : null;
    });
    // Unified hover lists traces in order. A transparent final trace adds just one condition row.
    plotData.push({
      x: hoverTrace.x, sourceRows: drawRows, yaxis: hoverTrace.yaxis,
      y: labels.map((label, point) => label && visibleTraces.some(trace => Number.isFinite(trace.y?.[point])) ? hoverY : null),
      text: labels, type: 'scatter', mode: 'lines', name: '工况', showlegend: false,
      line: {color: 'transparent', width: 0}, hovertemplate: '%{text}',
    });
  }
  if (replay && series.length) {
    const xs = series[0].x;
    for (const [column, band] of Object.entries(replay.bands)) {
      const axis = axisColumns.indexOf(column);
      if (axis < 0 || !showBands) continue;
      const yaxis = axis ? `y${axis+1}` : 'y';
      for (const [index, y] of [band.low, band.high].entries()) {
        plotData.push({x:replay.indices.map(row => xs[row]), sourceRows:replay.indices, y, yaxis,
          name:column + (index ? ' 预期上界' : ' 预期下界'), type:'scatter',mode:'lines',showlegend:false,
          line:{color:colors[axis*3 % colors.length],width:1,dash:'dash'},connectgaps:false});
      }
    }
    for (const column of axisColumns) {
      const axis = axisColumns.indexOf(column);
      const events = replay.events.filter(e => e.channel === column || (e.channel === '双发差值' && column === (axisColumns.includes('K1') ? 'K1' : 'K2')));
      if (!events.length) continue;
      const original = series.find(item => item.column === column && item.comparison_id === null);
      plotData.push({x:events.map(e=>xs[e.row]),sourceRows:events.map(e=>e.row),
        y:events.map(e=>e.channel === '双发差值' ? original?.y[e.row] : e.actual),
        yaxis:axis ? `y${axis+1}` : 'y',name:column+' 提示',type:'scatter',mode:'markers',
        marker:{symbol:'diamond',size:9,color:'#a52829'},text:events.map(e=>e.channel+' '+e.kind+' · '+e.first+' 秒'),
        customdata:events.map(e=>replay.events.indexOf(e)),hovertemplate:'%{text}<extra></extra>'});
    }
  }
  return <Card title="曲线分析" size="small">
    <Space direction="vertical" style={{width: '100%'}} size="middle">
      <Space wrap>
        <span>参数列</span>
        <Select aria-label="趋势参数列" mode="multiple" maxCount={10} value={columns} onChange={onColumnsChange} placeholder="选择参数列" options={numericColumns.map(column => ({label: column, value: column}))} maxTagCount="responsive" style={{width: 420, maxWidth: '100%'}}/>
        <span>绘图采样率</span>
        <Select aria-label="绘图采样率" value={drawStride} style={{width: 165}}
          options={[1, 2, 4, 8, 16, 32].map(stride => ({
            value: stride, label: (stride === 1 ? '全量' : '1/' + stride) +
              (sampleRateHz ? ' · ' + Number((sampleRateHz / stride).toPrecision(4)) + ' Hz' : ''),
          }))}
          onChange={stride => {
            setDrawStride(stride);
            try { sessionStorage.setItem('draw.sampleStride', String(stride)); } catch { /* session storage unavailable */ }
          }}/>
        <Typography.Text type="secondary">点击图例可显示/隐藏曲线，拖动图表可缩放{alignZero ? '横坐标' : ''}。</Typography.Text>
      </Space>
      {conditions && ('notice' in conditions ? <Typography.Text type="secondary">{conditions.notice}</Typography.Text> : <Space direction="vertical" size={4}>
        <Space wrap>
          <strong>工况</strong>
          {conditions.injected && <Tag color="volcano">注入异常轮次</Tag>}
          <Select aria-label="工况图层" value={layer} style={{width: 180}}
            options={[{value:'phase', label:'全程工况'}, {value:'altitude', label:'双发运行 · 高度'},
              {value:'speed', label:'双发运行 · 转速'}, {value:'ten', label:'异常检测 · 十种工况'}, {value:'monitor', label:'预警回放 · 五类大工况'}, {value:'off', label:'隐藏工况'}]}
            onChange={value => {setLayer(value); setFocusIndex(undefined); setEventIndex(undefined);}} />
          {!!spans?.length && <Select aria-label="定位工况片段" allowClear showSearch optionFilterProp="label" placeholder="全程 · 选择片段放大" style={{width: 430, maxWidth: '90vw'}}
            value={focusIndex} onChange={i=>{setEventIndex(undefined);setFocusIndex(i);}} options={spans.map((span, i) => ({value:i,
              label: span.label + (span.side ? ' · '+span.side : '') + '　' + span.first + ' – ' + span.last + '　' + span.seconds + ' 秒'}))} />}
        </Space>
        {spans && <Space wrap size={4}>{Array.from(new Set(spans.map(span => span.label))).map(label =>
          <Tag key={label} style={{backgroundColor: palette[label], color: '#17202a', borderColor: '#0002'}}>{label}</Tag>)}</Space>}
        {!!speedBand?.length && <Space wrap size={4}><Typography.Text type="secondary">顶部转速带</Typography.Text>
          {Array.from(new Set(speedBand.map(span => span.label))).map(label => <Tag key={label} style={{display: 'inline-flex', alignItems: 'center', gap: 6}}>
            <span aria-hidden style={{width: 16, height: 9, backgroundColor: speedBandColors[label]}}/>{label}</Tag>)}</Space>}
        {spans && !detectionLayer && <Typography.Text type="secondary">{!spans.length ? '本轮没有双发共同运行片段。请选择全程工况查看单发及启停状态。' : layer === 'phase'
          ? 'K1、K2 分别在连续转动中达到 65 满 1 秒确认运行。双发运行重叠时按高度细分；两侧退出运行相差不超过 2 秒标为共同停机降速。全程近地时，按双发低位平台、转速调整和末段回稳区分热身与待机。'
          : layer === 'altitude' ? '按双发运行首尾各 15 秒估计两端地面高度。持续离地面基准超过 100 满 10 秒后，用各端基准 +20 估计离地和返回边界。全程近地时，以各路平滑转速的第 10 百分位作低位参考；高出 3 满 5 秒识别调整，最后回到参考 +1 以内满 10 秒并接共同停机时标为待机。全程低位后共同停机则整段标为待机。高度先取约 2 秒居中中值。空中 10 秒净变化达到 ±50 标为爬升或下降；其余窗口用居中 60 秒复核：净变化达到 ±50、前后半段及当前窗同向时标为缓爬或缓降。'
          : 'K1、K2 各取 5 点居中中值后按 5 秒分窗。首末秒中位数变化达到 1 判为升降；两侧净变化均小于 1 时，任一侧窗内极差达到 2 标为波动，否则标为平稳。'}</Typography.Text>}
        {(layer === 'phase' || layer === 'altitude') && <Typography.Text type="secondary">
          划分后复核空中升降片段，原始 H_p 极差小于 200 时标为空中高度平稳。时长小于 30 秒的片段，极差阈值放宽至小于 300。
        </Typography.Text>}
        {layer === 'ten' && <Space wrap><Typography.Text type="secondary">按原图十种工况分别检测 K1、K2 和 N_TC。空白区间不评分。事件时间按整条曲线的工况标签回放定位。</Typography.Text>
          <a href="/api/monitor/reports/time-frequency?scheme=ten" target="_blank" rel="noreferrer">whole 十工况时频复核</a></Space>}
        {detectionLayer && monitorQuery.isLoading && <Spin size="small"/>}
        {detectionLayer && monitorQuery.isError && <Alert type="error" message="预警回放加载失败"/>}
        {monitor && 'notice' in monitor && <Typography.Text type="secondary">{monitor.notice}</Typography.Text>}
        {monitoring && ('notice' in monitoring ? <Typography.Text type="secondary">{monitoring.notice}</Typography.Text> : <>
          <Space wrap>
            <Tag>{monitoring.role}航次</Tag>
            {monitoring.role === '全量对照' && <Typography.Text type="secondary">曲线区间与其余航次对照，跨航次提示只用此前数据。</Typography.Text>}
            {monitoring.flightTrend && <Typography.Text>航次结束时 · {monitoring.flightTrend.epoch} ·
              可评 {monitoring.flightTrend.eligible} 项 · {monitoring.flightTrend.alerts.join('；') || (monitoring.flightTrend.eligible ? '无跨航次提示' : '暂无可评分项')}</Typography.Text>}
            <a href={`/api/monitor/reports/trend?scheme=${layer === 'ten' ? 'ten' : 'five'}`} target="_blank" rel="noreferrer">跨航次趋势</a>
            <a href={`/api/monitor/reports/events?scheme=${layer === 'ten' ? 'ten' : 'five'}`}>逐事件明细</a>
            <a href={`/api/monitor/reports/coverage?scheme=${layer === 'ten' ? 'ten' : 'five'}`}>各工况覆盖率</a>
            <Typography.Text>可评秒数　{Object.entries(monitoring.coverage).map(([ch,n])=>ch+' '+n).join('　')}</Typography.Text>
            <Button size="small" aria-pressed={showBands} onClick={()=>setShowBands(!showBands)}>{showBands?'隐藏':'显示'}预期区间</Button>
            <Select aria-label="定位异常事件" allowClear value={eventIndex} placeholder={monitoring.events.length+' 个候选事件'}
              style={{width:330}} onChange={i=>{setFocusIndex(undefined);setEventIndex(i);}}
              options={monitoring.events.map((e,i)=>({value:i,label:`${e.first} 秒 · ${e.channel} · ${e.kind}`}))}/>
          </Space>
          {event && <Typography.Text>{event.phase}　{event.channel} {event.kind}　实测 {event.actual}　
            {event.low !== null ? `预期 [${event.low}, ${event.high}]` : `阶段耗时参考上限 ${event.duration_limit} 秒`}　
            参照 {event.refs} 个航次　首次提示 {event.first} 秒　{event.closure}{event.recovered ? `（${event.recovered} 秒）` : ''}</Typography.Text>}
          <Typography.Text type="secondary">{monitoring.role==='参照' ? '此航次用于建立历史参照。' :
            '虚线为逐秒预期区间，空缺处为不可评。菱形标记首次提示，点击可查看证据。'}</Typography.Text>
        </>)}
      </Space>)}
      {filtering.isError && <Alert showIcon type="error" message="滤波处理失败，请检查参数后重试。当前显示原始曲线。" description={filtering.error instanceof Error ? filtering.error.message : undefined}/>}
      {rawError && <Alert showIcon type="error" message="原始趋势加载失败"/>}
      {result?.issues.map(issue => <Alert key={`${issue.comparison_id}-${issue.column}`} showIcon type="warning" message={`${issue.comparison_name} / ${issue.column} 未生成滤波曲线`} description={issue.message}/>)}
      <Spin spinning={isLoading || filteringPending}>
        {series.length ? <Plot fullX={series[0]?.x} spans={spans} speedBand={speedBand} palette={palette} focus={focus} axis={current.axis} onAxisChange={axis => change({ axis })} axisExtra={axisExtra} timeAvailable={!!(result ?? raw)?.time_column} indexValues={(result ?? raw)?.indices}
          xKind={((result ?? raw)?.x_kind ?? 'category') as XKind}
          data={plotData}
          onClick={e=>{const i=e.points?.[0]?.customdata; if (typeof i==='number') {setFocusIndex(undefined);setEventIndex(i);}}}
          onLegendClick={event => { const item = series[event.curveNumber]; if (item) toggleSeries(item); return false; }}
          onLegendDoubleClick={() => false}
          layout={{height: 500, autosize: true, margin: {t: 20, r: 8, b: 65, l: 8},
            xaxis: {title: {text: (result ?? raw)?.time_column || '索引'}, uirevision: `${dataFileId}:${columns.join('|')}`},
            ...yAxes,
            legend: {orientation: 'h', y: -0.2}, hovermode: 'x unified'}}
          config={{responsive: true, displaylogo: false, scrollZoom: true}} useResizeHandler style={{width: '100%'}}
        /> : <Space orientation="vertical" style={{width: '100%'}}>{axisExtra}<Empty description={numericColumns.length ? '请选择参数列' : '暂无可绘制的数值列'}/></Space>}
      </Spin>
      <Collapse items={[{key: 'filters', label: '滤波对比：选择滤波器和参数，添加多条分析曲线', children: <>
        <FilterConfigPanel context="analysis" value={filterConfig} onChange={value => {if (value) change({ filterConfig: value });}}/>
        <Space wrap>
          <Input aria-label="对比曲线名称" value={name} maxLength={200} onChange={event => change({ name: event.target.value })} placeholder="对比方案名称" style={{width: 220}}/>
          <Button type="primary" onClick={() => void addComparison()} loading={filteringPending} disabled={!columns.length || !name.trim() || comparisons.length >= 8}>处理并添加对比曲线</Button>
          <Typography.Text type="secondary">最多 8 个方案；调整参数后再次添加即可对比。已添加曲线保留当时参数。</Typography.Text>
        </Space>
      </>}]} />
      {comparisons.length > 0 && <Space wrap>
        {series.map(item => {
          const hidden = isHidden(item);
          const label = traceLabel(item);
          return <Tag key={traceKey(item)} color={traceColor(item)} role="button" tabIndex={0}
            aria-label={`切换曲线：${label}`} aria-pressed={!hidden}
            title={hidden ? '点击显示曲线' : '点击隐藏曲线'}
            style={{cursor: 'pointer', opacity: hidden ? 0.4 : 1, textDecoration: hidden ? 'line-through' : undefined}}
            onClick={() => toggleSeries(item)} onKeyDown={event => {
              if (event.key === 'Enter' || event.key === ' ') {
                event.preventDefault();
                toggleSeries(item);
              }
            }}>{label}</Tag>;
        })}
        <Button size="small" disabled={filteringPending} onClick={() => change({ comparisons: [], hiddenSeries: [], traceVisibility: {} })}>清除全部对比</Button>
        <Collapse size="small" items={[{key: 'snapshots', label: '管理对比方案', children: comparisons.map(item => <div key={item.id}>
          <Space><Typography.Text strong>{item.name}</Typography.Text>
            <Button size="small" disabled={filteringPending} onClick={() => removeComparison(item.id)}>移除方案</Button>
          </Space>
          <pre style={{whiteSpace: 'pre-wrap', overflowWrap: 'anywhere'}}>{JSON.stringify(item.filter_config, null, 2)}</pre>
        </div>)}]} />
      </Space>}
      {(result ?? raw) && <Typography.Text type="secondary">原始数据共 {(result ?? raw)?.total_rows} 行，绘图使用 {drawRows.length} 个采样位置。</Typography.Text>}
    </Space>
  </Card>;
}
