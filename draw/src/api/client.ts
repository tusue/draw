/** Replace this adapter to use another project's API. Responses here are plain JSON. */
const base = '/api';
async function request<T>(method: string, path: string, body?: unknown, options?: {signal?: AbortSignal; params?: Record<string, unknown>}): Promise<T> {
  const url = new URL(base + path, window.location.origin);
  for (const [key, value] of Object.entries(options?.params ?? {})) if (value !== undefined) url.searchParams.set(key, String(value));
  const response = await fetch(url, {method, signal: options?.signal, headers: {'Content-Type': 'application/json'}, body: body === undefined ? undefined : JSON.stringify(body)});
  const result = await response.json();
  if (!response.ok) throw new Error(typeof result.detail === 'string' ? result.detail : JSON.stringify(result.detail ?? result));
  return result as T;
}
export default {
 get: <T>(path: string, options?: {signal?: AbortSignal; params?: Record<string, unknown>}) => request<T>('GET', path, undefined, options),
 post: <T>(path: string, body: unknown, options?: {signal?: AbortSignal; params?: Record<string, unknown>}) => request<T>('POST', path, body, options),
};
