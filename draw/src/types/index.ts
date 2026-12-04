export type XKind = 'index' | 'clock' | 'datetime' | 'numeric' | 'category';

export interface DataSeriesItem {
  column: string;
  x: Array<string | number>;
  y: Array<number | null>;
}

export interface DataSeries {
  id: number;
  columns: string[];
  time_column: string | null;
  x_kind?: XKind;
  sampling: string;
  limit: number;
  total_rows: number;
  indices?: number[];
  series: DataSeriesItem[];
}
