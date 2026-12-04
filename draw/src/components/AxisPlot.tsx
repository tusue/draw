import { useState } from 'react';
import type { ComponentProps, ReactNode } from 'react';
import { Select, Space, Typography } from 'antd';
import Plot from 'react-plotly.js';
import { conditionColors, speedBandColors, type ConditionSpan } from './conditions';
import type { XKind } from '../types';

type Props = Omit<ComponentProps<typeof Plot>, 'data' | 'layout'> & {
  fullX?: Array<string | number>;
  spans?: ConditionSpan[];
  speedBand?: ConditionSpan[];
  palette?: Record<string, string>;
  focus?: ConditionSpan;
  timeAvailable?: boolean;
  indexValues?: number[];
  axis?: 'time' | 'index';
  xKind?: XKind;
  onAxisChange?: (axis: 'time' | 'index') => void;
  axisExtra?: ReactNode;
  data: Array<{x?: Array<string | number>; y?: Array<number | null | undefined>; [key: string]: unknown}>;
  layout?: {xaxis?: Record<string, unknown>; yaxis?: Record<string, unknown>; uirevision?: string | number; [key: string]: unknown};
};

/** Keep axis selection local to each chart and preserve source sample positions. */
export default function AxisPlot({fullX, spans, speedBand, palette = conditionColors, focus, timeAvailable = true, indexValues, axis: controlledAxis, xKind = 'category', onAxisChange, axisExtra, data, layout, ...props}: Props) {
  const [localAxis, setAxis] = useState<'time' | 'index'>(timeAvailable ? 'time' : 'index');
  const axis = controlledAxis ?? localAxis;
  const useTime = timeAvailable && axis === 'time';
  const kind: XKind = useTime ? xKind : 'index';
  // clock/datetime carry milliseconds, so a date axis formats them; numeric and index stay linear.
  const xType = kind === 'datetime' || kind === 'clock' ? 'date' : kind === 'category' ? 'category' : 'linear';
  const clockFormat = kind === 'clock' ? {tickformat: '%H:%M:%S', hoverformat: '%H:%M:%S'} : {};
  const categoryFit = kind === 'category' ? {nticks: 10, automargin: true} : {};
  const layoutTitle = (layout?.xaxis?.title as {text?: string} | undefined)?.text;
  // clock/datetime x values are UTC-based milliseconds; Plotly renders date axes in the local
  // timezone, so shift by the browser offset to show the wall clock time recorded in the data.
  const coordinates = fullX ?? data[0]?.x;
  const firstX = coordinates?.[0];
  const shiftMs = kind === 'clock' || kind === 'datetime'
    ? new Date(kind === 'clock' ? 0 : (typeof firstX === 'number' ? firstX : 0)).getTimezoneOffset() * 60000
    : 0;
  const shiftX = (values?: Array<string | number>) => shiftMs === 0 ? values
    : values?.map(value => typeof value === 'number' ? value + shiftMs : value);
  const coordinate = (index: number) => {
    const value = useTime ? coordinates?.[index] : (indexValues?.[index] ?? index);
    return typeof value === 'number' ? value + shiftMs : value;
  };
  const focusRange = focus && [coordinate(Math.max(0, focus.start - 1)), coordinate(Math.min((coordinates?.length ?? 1) - 1, focus.end + 1))];
  const bands = (items: ConditionSpan[], bottom: number, palette: Record<string, string>) => items.map(span => ({
    type: 'rect' as const, xref: 'x' as const, yref: 'paper' as const,
    x0: coordinate(span.start), x1: coordinate(Math.min(span.end + 1, (coordinates?.length ?? 1) - 1)),
    y0: bottom, y1: 1, layer: 'below' as const, line: {width: 0},
    fillcolor: palette[span.label],
  }));
  const shapes = [...bands(spans ?? [], 0, palette), ...bands(speedBand ?? [], 0.947, speedBandColors)];
  return <div>
    <Space wrap style={{marginBottom: 12}}>
      <span>横坐标</span>
      <Select aria-label="绘图横坐标" value={useTime ? 'time' : 'index'} onChange={(value: 'time' | 'index') => { setAxis(value); onAxisChange?.(value); }}
        style={{width: '12em', minWidth: 190}} options={[
          {value: 'time', label: '时间', disabled: !timeAvailable},
          {value: 'index', label: '值的索引'},
        ]}/>
      {axisExtra}
      {!timeAvailable && <Typography.Text type="secondary">无时间数据，使用值的索引（从 0 开始）。</Typography.Text>}
    </Space>
    <Plot {...props} data={data.map(({sourceRows, ...trace}) => ({...trace,
      hovertext: !timeAvailable ? trace.x : trace.hovertext,
      x: useTime ? shiftX(trace.x) : (sourceRows as number[] | undefined) ?? indexValues ?? Array.from({length: trace.y?.length ?? 0}, (_, index) => index),
    }))} layout={{...layout, shapes,
      xaxis: {...layout?.xaxis, title: {text: useTime ? (layoutTitle ?? '时间') : '值的索引（从 0 开始）'},
        type: xType, tickangle: kind === 'category' ? -30 : 0, autorange: !focusRange, range: focusRange,
        ...clockFormat, ...categoryFit,
        uirevision: `${(layout?.xaxis?.uirevision as string | number | undefined) ?? ''}:${useTime ? 'time' : 'index'}:${kind}:${focus?.start ?? ''}:${focus?.end ?? ''}`},
    }}/>
  </div>;
}
