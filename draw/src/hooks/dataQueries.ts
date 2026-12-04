import { queryOptions } from '@tanstack/react-query';
import * as api from '../api/data';
import type { TrendFilterComparison } from '../api/data';
const curveCache = { staleTime: 0, gcTime: 30 * 60 * 1000, retry: false as const };
export const dataSeriesQuery = (id: number, columns: string[], timeColumn?: string, silent = false, dataDir?: string) => queryOptions({
  ...curveCache,
  queryKey: ['dataSeries', id, columns, timeColumn, dataDir],
  queryFn: ({ signal }) => api.getDataSeries(id, columns, timeColumn, { signal, silent, dataDir }),
});

export const filteredSeriesQuery = (id: number, columns: string[], timeColumn: string | undefined, comparisons: TrendFilterComparison[], silent = false, dataDir?: string) => queryOptions({
  ...curveCache,
  queryKey: ['trendFilterComparisons', id, columns, timeColumn, comparisons, dataDir],
  queryFn: ({ signal }) => api.filterDataSeries(id, columns, comparisons, timeColumn, { signal, silent, dataDir }),
});

