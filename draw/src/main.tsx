/// <reference types="vite/client" />
import { useCallback, useEffect, useState } from 'react';
import { createRoot } from 'react-dom/client';
import { QueryClient, QueryClientProvider } from '@tanstack/react-query';
import { Alert, Button, Input, Modal, Select, Space, Tag, Typography } from 'antd';
import DataTrendAnalysis from './components/DataTrendAnalysis';
import './layout.css';
const client = new QueryClient();
interface FileRow { id: number; name: string; has_time?: boolean }
interface Meta { conditions?: import('./components/conditions').Conditions | null; columns: string[]; all_columns: string[]; time_candidates?: string[]; sample_rate_hz?: number | null; total_rows: number }
interface Browse { path: string | null; parent: string | null; dirs: Array<{name: string; path: string; csv: boolean}> }
const TAB_DIR_KEY = 'portable-flight-trend.tab-dir.v1';
const LAST_FILE_KEY = 'portable-flight-trend.last-file.v1';
function fileListLabel(name: string): string {
  const basename = name.split(/[\\/]/).pop() ?? name;
  const match = /(?:^|_)(\d{4})(\d{2})(\d{2})_(?:[01]\d|2[0-3])[0-5]\d[0-5]\d_(\d+)\.(?:csv|txt)$/i.exec(basename);
  if (!match) return name;
  const [, year, month, day, round] = match;
  const date = year + '-' + month + '-' + day;
  const parsed = new Date(date + 'T00:00:00Z');
  if (!Number.isFinite(parsed.getTime()) || !parsed.toISOString().startsWith(date + 'T')) return name;
  return date + ' · 第 ' + round.replace(/^0+(?=\d)/, '') + ' 轮';
}

/** Prefer the file used last for this folder, then any file that actually has a time column. */
function pickInitialFile(rows: FileRow[], dir?: string): FileRow | undefined {
  let remembered: string | undefined;
  try { remembered = dir ? JSON.parse(sessionStorage.getItem(LAST_FILE_KEY) ?? '{}')[dir] : undefined; } catch { remembered = undefined; }
  return rows.find(row => row.name === remembered) ?? rows.find(row => row.has_time) ?? rows[0];
}
function rememberFile(dir: string | undefined, name: string) {
  if (!dir) return;
  try {
    const map = JSON.parse(sessionStorage.getItem(LAST_FILE_KEY) ?? '{}');
    map[dir] = name;
    sessionStorage.setItem(LAST_FILE_KEY, JSON.stringify(map));
  } catch { /* storage unavailable: selection just won't persist */ }
}
async function jsonFetch(url: string, init?: RequestInit) {
  const r = await fetch(url, init);
  if (!r.ok) { const d = await r.json().catch(() => ({})); throw new Error(typeof d.detail === 'string' ? d.detail : '请求失败: ' + url); }
  return r.json();
}

/** Server-side folder browser: the API runs on this machine, so the page can navigate its disks. */
function FolderPicker({open, current, onClose, onPicked}: {open: boolean; current?: string; onClose: () => void; onPicked: (files: FileRow[], dir: string) => void}) {
  const [browse, setBrowse] = useState<Browse>();
  const [input, setInput] = useState('');
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState('');
  const go = useCallback((path?: string) => {
    setInput(path ?? '');
    setBrowse(undefined);
    setBusy(true);
    setError('');
    jsonFetch(`/api/browse${path ? `?path=${encodeURIComponent(path)}` : ''}`)
      .then((next: Browse) => { setBrowse(next); setInput(next.path ?? ''); })
      .catch(e => setError(String(e)))
      .finally(() => setBusy(false));
  }, []);
  useEffect(() => { if (open) go(current || undefined); }, [open, current, go]);
  const pick = () => {
    const path = input.trim();
    if (busy || !path) return;
    setBusy(true); setError('');
    jsonFetch('/api/data_dir', {method: 'POST', headers: {'Content-Type': 'application/json'}, body: JSON.stringify({path})})
      .then(d => onPicked(d.files, d.dir)).catch(e => setError(String(e))).finally(() => setBusy(false));
  };
  return <Modal open={open} title="选择数据文件夹" onCancel={() => { if (!busy) onClose(); }} onOk={pick} okText="选择此文件夹" okButtonProps={{disabled: busy || !input.trim(), loading: busy}} cancelButtonProps={{disabled: busy}} width={600}>
    {error && <Alert type="error" title={error} style={{marginBottom: 8}}/>}
    <Space.Compact style={{width: '100%', marginBottom: 8}}>
      <Input aria-label="目录路径" value={input} disabled={busy} onChange={e => setInput(e.target.value)} placeholder="粘贴目录路径后点“选择此文件夹”" onPressEnter={() => { if (!busy) go(input.trim() || undefined); }}/>
      <Button disabled={busy} onClick={() => go(input.trim() || undefined)}>打开</Button>
    </Space.Compact>
    <Space style={{marginBottom: 8}}>
      <Button size="small" disabled={busy || !browse?.parent} onClick={() => go(browse?.parent ?? undefined)}>上一级</Button>
      <Typography.Text type="secondary" style={{wordBreak: 'break-all'}}>{browse?.path ?? '选择盘符，进入含 CSV 的文件夹后点“选择此文件夹”'}</Typography.Text>
    </Space>
    <div style={{height: 320, overflow: 'auto', border: '1px solid rgba(5,5,5,0.08)', borderRadius: 6}}>
      {browse?.dirs.map(d => <div key={d.path} role="button" tabIndex={0} aria-disabled={busy} onClick={() => { if (!busy) go(d.path); }} onKeyDown={e => { if (!busy && e.key === 'Enter') go(d.path); }}
        style={{padding: '6px 12px', cursor: 'pointer', display: 'flex', justifyContent: 'space-between', alignItems: 'center'}}>
        <span>📁 {d.name}</span>{d.csv && <Tag color="green">含 CSV</Tag>}
      </div>)}
      {browse && !browse.dirs.length && <div style={{padding: 12}}><Typography.Text type="secondary">无子文件夹</Typography.Text></div>}
    </div>
  </Modal>;
}

function Demo() {
  const [files, setFiles] = useState<FileRow[]>([]);
  const [dir, setDir] = useState<string>();
  const [fileId, setFileId] = useState<number>();
  const [meta, setMeta] = useState<Meta>();
  const [error, setError] = useState('');
  const [columns, setColumns] = useState<string[]>([]);
  const [time, setTime] = useState<string>();
  const [picker, setPicker] = useState(false);
  const [epoch, setEpoch] = useState(0);
  useEffect(() => {
    let savedDir: string | null = null;
    try { savedDir = sessionStorage.getItem(TAB_DIR_KEY); } catch { /* use the default folder */ }
    const linkDir = new URLSearchParams(window.location.search).get('data_dir');
    const filesAt = (path: string) => jsonFetch(`/api/files?data_dir=${encodeURIComponent(path)}`);
    const initialFiles = linkDir ? filesAt(linkDir) : jsonFetch('/api/files').then(defaults =>
      defaults.dir === '/input' || savedDir === null ? defaults : filesAt(savedDir));
    initialFiles.then(d => {
      try { sessionStorage.setItem(TAB_DIR_KEY, d.dir ?? ''); } catch { /* retain the folder in memory */ }
      setFiles(d.files);
      setDir(d.dir ?? undefined);
      const requested = new URLSearchParams(window.location.search).get('file');
      const selected = d.files.find((row: FileRow) => row.name === requested);
      setFileId(selected?.id ?? pickInitialFile(d.files, d.dir ?? undefined)?.id);
    }).catch(e => setError(String(e)));
  }, []);
  useEffect(() => {
    if (fileId === undefined) return;
    const request = new AbortController();
    jsonFetch(`/api/data/files/${fileId}/metadata?data_dir=${encodeURIComponent(dir ?? '')}`, {signal: request.signal}).then((m: Meta) => {
      if (request.signal.aborted) return;
      const nextTime = m.time_candidates?.[0] ?? (m.all_columns.includes('time') ? 'time' : undefined);
      const available = m.columns.filter(column => column !== nextTime);
      setMeta(m);
      setError('');
      setTime(nextTime);
      setColumns(previous => {
        const shared = previous.filter(column => available.includes(column));
        if (shared.length) return shared;
        if (m.conditions && ['N_TC', 'K1', 'K2'].every(column => available.includes(column))) return ['N_TC', 'K1', 'K2'].filter(column => available.includes(column));
        return available.slice(0, 1);
      });
    }).catch(error => {
      if (!request.signal.aborted) setError(String(error));
    });
    return () => request.abort();
  }, [fileId, dir, epoch]);
  const selectFile = useCallback((row: FileRow) => {
    if (row.id === fileId) return;
    rememberFile(dir, row.name);
    setError('');
    setMeta(undefined);
    setFileId(row.id);
  }, [dir, fileId]);
  const fileIndex = files.findIndex(row => row.id === fileId);
  const previousFile = files[fileIndex - 1];
  const nextFile = fileIndex >= 0 ? files[fileIndex + 1] : undefined;
  useEffect(() => {
    if (picker) return;
    const onKeyDown = (event: KeyboardEvent) => {
      if (event.defaultPrevented || event.isComposing || event.altKey || event.ctrlKey || event.metaKey || event.shiftKey) return;
      const target = event.target;
      if (target instanceof Element && target.closest('input, textarea, select, [contenteditable], [role="combobox"], [role="slider"], [role="dialog"]')) return;
      const row = event.key === 'ArrowLeft' ? previousFile : event.key === 'ArrowRight' ? nextFile : undefined;
      if (!row) return;
      event.preventDefault();
      selectFile(row);
    };
    window.addEventListener('keydown', onKeyDown);
    return () => window.removeEventListener('keydown', onKeyDown);
  }, [picker, previousFile, nextFile, selectFile]);
  const fileNavigation = files.length > 1 && <Space.Compact role="group" aria-label="快速切换数据文件">
    <Button disabled={!previousFile} aria-keyshortcuts="ArrowLeft" title="切换到上一个数据文件（←）" onClick={() => previousFile && selectFile(previousFile)}>← 上一个文件</Button>
    <Button disabled={!nextFile} aria-keyshortcuts="ArrowRight" title="切换到下一个数据文件（→）" onClick={() => nextFile && selectFile(nextFile)}>下一个文件 →</Button>
  </Space.Compact>;
  const applyFiles = (rows: FileRow[], nextDir: string) => {
    const address = new URL(window.location.href);
    if (address.searchParams.has('data_dir')) {
      address.searchParams.delete('data_dir');
      address.searchParams.delete('file');
      window.history.replaceState(null, '', address);
    }
    try { sessionStorage.setItem(TAB_DIR_KEY, nextDir); } catch { /* retain the folder in memory */ }
    setError('');
    setDir(nextDir);
    setFiles(rows);
    setMeta(undefined);
    setColumns([]);
    setTime(undefined);
    setFileId(pickInitialFile(rows, nextDir)?.id);
    setEpoch(v => v + 1);
    setPicker(false);
  };
  return <main className="draw-layout">
    <aside className="draw-sidebar" aria-label="数据来源">
      <div className="draw-sidebar-heading">
        <strong>数据文件夹</strong>
        <Button size="small" onClick={() => setPicker(true)}>选择文件夹</Button>
      </div>
      {dir && <Typography.Text type="secondary" className="draw-folder-path">{dir}</Typography.Text>}
      {!!files.length && <div className="draw-sidebar-field">
        <strong>数据文件</strong>
        <select aria-label="数据文件" className="draw-file-list" size={10} value={fileId ?? ''}
          onChange={event => {
            const row = files.find(f => String(f.id) === event.currentTarget.value);
            if (row) selectFile(row);
          }}>
          {files.map(file => <option key={file.id} value={file.id} title={file.name}>{fileListLabel(file.name)}</option>)}
        </select>
      </div>}
      {dir && !files.length && <Alert type="warning" title="该文件夹下没有 CSV 文件"/>}
      {meta && <div className="draw-sidebar-field">
        <strong>时间列</strong>
        <Select aria-label="时间列" allowClear placeholder="无时间列" value={time}
          options={meta.all_columns.map(c => ({value: c, label: c}))}
          onChange={c => { setTime(c); setColumns(v => v.filter(x => x !== c)); }}/>
      </div>}
    </aside>
    <div className="draw-content">
      {error && <Alert type="error" title={error}/>}
      {!dir && <Alert type="info" title="未选择数据文件夹，当前为合成演示数据"/>}
      {meta && fileId !== undefined
        ? <DataTrendAnalysis dataFileId={fileId} dataDir={dir ?? ''} columns={columns} numericColumns={meta.columns.filter(c => c !== time)} timeColumn={time} onColumnsChange={setColumns} conditions={meta.conditions} sampleRateHz={meta.sample_rate_hz ?? undefined} axisExtra={fileNavigation}/>
        : fileNavigation}
    </div>
    <FolderPicker open={picker} current={dir} onClose={() => setPicker(false)} onPicked={applyFiles}/>
  </main>;
}
createRoot(document.getElementById('root')!).render(<QueryClientProvider client={client}><Demo/></QueryClientProvider>);
