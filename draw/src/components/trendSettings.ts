import type { FilterConfig } from '../api/filter';
import type { TrendFilterComparison } from '../api/data';

export interface TrendSettings {
  filterConfig: FilterConfig;
  name: string;
  comparisons: TrendFilterComparison[];
  axis: 'time' | 'index';
  hiddenSeries?: string[];
  traceVisibility?: Record<string, boolean>;
}
export const createTrendSettings = (): TrendSettings => ({ filterConfig: {schema_version: '1.0', enabled: true, sample_rate_hz: null, steps: [{type: 'moving_average', enabled: true, params: {window: 5}}]}, name: '滤波方案 1', comparisons: [], axis: 'time' });
