export interface ConditionSpan {
  label: string;
  side?: string;
  start: number;
  end: number;
  first: string;
  last: string;
  seconds: number;
}
export interface MonitorEvent {
  channel: string; kind: string; phase: string; side: string; first: number; start: number; end: number;
  row: number; actual: number; low: number | null; high: number | null; refs: number; duration_limit?: number; closure?:string; recovered?:number;
}
export interface Monitoring {
  role: string;
  indices: number[];
  bands: Record<string, {low: (number|null)[]; high: (number|null)[]}>;
  events: MonitorEvent[];
  flightTrend?: {eligible: number; epoch: string; alerts: string[]};
  coverage: Record<string, number>;
}
export type MonitorConditions = {notice: string} | {
  phase: ConditionSpan[]; injected: boolean; monitoring: Monitoring | {notice: string};
};
export type DetailLayer = 'phase' | 'altitude' | 'speed';
export type Conditions = {notice: string} | (Record<DetailLayer, ConditionSpan[]> & {injected: boolean});
export const monitorColors: Record<string, string> = {
  '启动过程':'#ffe0ad','单发运行':'#bce9d8','双发地面运行':'#f8efbd','双发空中运行':'#d8eaf8',
  '停机降速':'#edcdcb','启动前':'#f1f2f4','停机后':'#d2d7de','观测不足':'#bebfc4',
};


export const conditionColors: Record<string, string> = {
  '启动前 · N_TC 低位': '#eef0f2', '启动前 · N_TC 高转速': '#f4b3db', '顺序启动': '#ffbc79',
  'K1单发运行': '#83d5d8', 'K2单发运行': '#eda5ca', 'K1启动': '#b6eee0', 'K2启动': '#ffcf91',
  'K1停机降速': '#ccb1c8', 'K2停机降速': '#f2b594', 'K1低速转动': '#d5e6e5', 'K2低速转动': '#f0dac6',
  '未建立运行 · N_TC 低位': '#eef0f2', '未建立运行 · N_TC 高转速': '#f4b3db',
  '共同停机降速': '#e49b96', '停机后': '#b5bfce', '无有效读数': '#989898',
  '起飞前热身': '#f6dc7f', '停机前待机': '#ceb4ef', '地面转速调整': '#e8b396',
  '空中缓爬': '#cfedb8', '空中缓降': '#ffe3aa', '窗内转速波动': '#8ed9de',
  '空中爬升': '#97d9af', '空中高度平稳': '#c6e5ff', '空中下降': '#ffae99',
  '共同升速': '#96d8bb', '共同降速': '#ffb581', '转速平稳': '#d9e0e9', '两侧变化不一致': '#e3b2da',
  '观测不足': '#b7babd',
};
export const speedBandColors: Record<string, string> = {
  '共同升速': '#007b56', '共同降速': '#c54500', '转速平稳': '#b4bfcc',
  '窗内转速波动': '#087d95', '两侧变化不一致': '#832484', '观测不足': '#313841',
};
