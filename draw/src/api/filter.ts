import client from './client';

export type FilterKind = 'moving_average' | 'median' | 'savgol' | 'lowpass' | 'highpass' | 'bandpass' | 'notch';
export interface FilterStep { type: FilterKind; enabled: boolean; params: Record<string, number> }
export interface FilterConfig { schema_version: '1.0'; enabled: boolean; sample_rate_hz: number | null; steps: FilterStep[] }
export interface FilterPreset { id: number; name: string; filter_config: FilterConfig; config_hash: string }
export const disabledFilter: FilterConfig = { schema_version: '1.0', enabled: false, sample_rate_hz: null, steps: [] };
// Portable demo: presets belong to this tab. Replace with a server adapter if needed.
const key = 'portable-flight-trend.filter-presets.v1';
export const listFilterPresets = async (): Promise<FilterPreset[]> => JSON.parse((sessionStorage.getItem(key) ?? localStorage.getItem(key)) ?? '[]');
export const validateFilter = (config: FilterConfig): Promise<{filter_config: FilterConfig; config_hash: string}> => client.post('/filter-presets/validate', config);
export async function saveFilterPreset(name: string, config: FilterConfig, id?: number): Promise<FilterPreset> {
 const valid = await validateFilter(config);
 const rows = await listFilterPresets();
 const row = {id: id ?? Math.max(0, ...rows.map(item => item.id)) + 1, name, filter_config: valid.filter_config, config_hash: valid.config_hash};
 sessionStorage.setItem(key, JSON.stringify([...rows.filter(item => item.id !== row.id), row])); return row;
}
export async function deleteFilterPreset(id: number) { sessionStorage.setItem(key, JSON.stringify((await listFilterPresets()).filter(item => item.id !== id))); }
export const importFilterPreset = (body: {name: string; filter_config: FilterConfig}) => saveFilterPreset(body.name, body.filter_config);
