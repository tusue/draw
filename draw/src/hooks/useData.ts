import { useQuery } from '@tanstack/react-query';
import { dataSeriesQuery } from './dataQueries';
export function useDataSeries(id: number, columns: string[], timeColumn?: string, active = true, dataDir?: string) {
 return useQuery({...dataSeriesQuery(id, columns, timeColumn, false, dataDir), enabled: active && columns.length > 0});
}
