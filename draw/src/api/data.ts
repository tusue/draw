import client from './client';
import type { DataSeries } from '../types';
interface DataReadOptions { signal?: AbortSignal; silent?: boolean; dataDir?: string }
export interface TrendFilterComparison {
  id: string;
  name: string;
  filter_config: import('./filter').FilterConfig;
  filter_config_hash?: string;
}

export interface FilteredDataSeries extends Omit<DataSeries, 'series'> {
  series: Array<DataSeries['series'][number] & {comparison_id: string | null; comparison_name: string}>;
  comparisons: TrendFilterComparison[];
  issues: Array<{column: string; comparison_id: string; comparison_name: string; message: string}>;
}

export function filterDataSeries(id: number, columns: string[], comparisons: TrendFilterComparison[], timeColumn?: string, options?: DataReadOptions): Promise<FilteredDataSeries> {
  return client.post(`/data/files/${id}/series/filter`, {columns, comparisons, time_column: timeColumn, sampling: 'full'}, {...options, params: {data_dir: options?.dataDir}});
}

export function getDataSeries(
  id: number,
  columns: string[],
  timeColumn?: string,
  options?: DataReadOptions
): Promise<DataSeries> {
  return client.get(`/data/files/${id}/series`, {
    ...options,
    params: {
      columns: columns.join(','),
      time_column: timeColumn,
      sampling: 'full',
      data_dir: options?.dataDir,
    },
  });
}

