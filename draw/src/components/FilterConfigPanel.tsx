import { useState } from 'react';
import { Alert, Button, Card, Checkbox, Input, InputNumber, Popconfirm, Select, Space, Typography, Upload, message } from 'antd';
import { useQuery, useQueryClient } from '@tanstack/react-query';
import { deleteFilterPreset, disabledFilter, importFilterPreset, listFilterPresets, saveFilterPreset, validateFilter } from '../api/filter';
import type { FilterConfig, FilterKind, FilterStep } from '../api/filter';

const kinds: Record<FilterKind, {label: string; params: Record<string, number>}> = {
  moving_average: {label: '移动平均', params: {window: 5}},
  median: {label: '中值', params: {window: 5}},
  savgol: {label: 'Savitzky–Golay', params: {window: 7, polyorder: 2}},
  lowpass: {label: 'Butterworth 低通', params: {order: 4, cutoff_hz: 1}},
  highpass: {label: 'Butterworth 高通', params: {order: 4, cutoff_hz: 1}},
  bandpass: {label: 'Butterworth 带通', params: {order: 4, low_hz: 1, high_hz: 3}},
  notch: {label: '陷波', params: {frequency_hz: 50, quality_factor: 30}},
};
const labels: Record<string, string> = {window: '窗口点数（奇数）', polyorder: '多项式阶数', order: '滤波阶数', cutoff_hz: '截止频率 Hz', low_hz: '下限 Hz', high_hz: '上限 Hz', frequency_hz: '中心频率 Hz', quality_factor: '品质因数 Q'};

export default function FilterConfigPanel({value, onChange, inherited, hasModel = false, context = 'model'}: {
  value?: FilterConfig; onChange?: (value: FilterConfig | undefined) => void; inherited?: FilterConfig; hasModel?: boolean; context?: 'model' | 'analysis';
}) {
  const config = value ?? inherited ?? disabledFilter;
  const [name, setName] = useState('');
  const [presetId, setPresetId] = useState<number>();
  const [busy, setBusy] = useState(false);
  const presets = useQuery({queryKey: ['filterPresets'], queryFn: listFilterPresets});
  const qc = useQueryClient();
  const change = (next: FilterConfig) => onChange?.(structuredClone(next));
  const update = (index: number, step: FilterStep) => change({...config, steps: config.steps.map((item, i) => i === index ? step : item)});
  const move = (index: number, offset: number) => {
    const steps = [...config.steps];
    [steps[index], steps[index + offset]] = [steps[index + offset], steps[index]];
    change({...config, steps});
  };
  const act = async (fn: () => Promise<void>) => {setBusy(true); try {await fn();} catch { /* request errors are displayed by client */ } finally {setBusy(false);} };
  const save = (replace: boolean) => act(async () => {
    const row = await saveFilterPreset(name, config, replace ? presetId : undefined);
    setPresetId(row.id); setName(row.name);
    await qc.invalidateQueries({queryKey: ['filterPresets']}); message.success('滤波方案已保存');
  });
  const exportConfig = () => act(async () => {
    const validated = await validateFilter(config);
    const url = URL.createObjectURL(new Blob([JSON.stringify({name: name.trim() || '滤波方案', filter_config: validated.filter_config}, null, 2)], {type: 'application/json'}));
    const anchor = document.createElement('a'); anchor.href = url; anchor.download = 'filter-config.json'; anchor.click(); URL.revokeObjectURL(url);
  });
  return <Card size="small" title="滤波配置" style={{marginBottom: 16}}>
    <Space wrap style={{marginBottom: 12}}>
      <Checkbox checked={config.enabled} onChange={event => change({...config, enabled: event.target.checked})}>启用可选滤波</Checkbox>
      <Typography.Text type="secondary">{value === undefined && hasModel ? '当前继承模型配置' : '当前使用本次配置'}</Typography.Text>
      {hasModel && <Button size="small" onClick={() => onChange?.(undefined)}>恢复继承</Button>}
    </Space>
    {hasModel && value !== undefined && JSON.stringify(value) !== JSON.stringify(inherited ?? disabledFilter) && <Alert style={{marginBottom: 12}} showIcon type="warning" message="本次配置覆盖模型滤波配置，输入分布可能变化。修改后需重新预检。"/>}
    <Typography.Paragraph type="secondary">按采样点连续滤波，跨裁剪时间缺口处理，不补点、不分段。{context === 'analysis' ? '每个对比方案独立处理完整原始序列，并绘制全部结果。' : '启用时替代已有固定平滑；关闭时恢复原处理。'}频域滤波使用手动填写的原始采样率。</Typography.Paragraph>
    <Space wrap style={{marginBottom: 12}}>
      <span>原始采样率 Hz</span><InputNumber aria-label="原始采样率 Hz" min={0.000001} value={config.sample_rate_hz} onChange={rate => change({...config, sample_rate_hz: rate})}/>
      <Button disabled={config.steps.length >= 32} onClick={() => change({...config, steps: [...config.steps, {type: 'moving_average', enabled: true, params: {window: 5}}]})}>添加滤波步骤</Button>
    </Space>
    {config.steps.map((step, index) => <Card size="small" key={index} style={{marginBottom: 8}}>
      <Space wrap>
        <Typography.Text>{index + 1}.</Typography.Text>
        <Checkbox checked={step.enabled} onChange={event => update(index, {...step, enabled: event.target.checked})}>启用</Checkbox>
        <Select aria-label={`步骤 ${index + 1} 滤波器`} style={{width: 210}} value={step.type} options={Object.entries(kinds).map(([kind, item]) => ({value: kind, label: item.label}))} onChange={(kind: FilterKind) => update(index, {...step, type: kind, params: {...kinds[kind].params}})}/>
        {Object.entries(step.params).map(([key, number]) => <label key={key}>{labels[key]} <InputNumber aria-label={`步骤 ${index + 1} ${labels[key]}`} value={number} precision={['window','polyorder','order'].includes(key) ? 0 : undefined} onChange={next => {if (next !== null) update(index, {...step, params: {...step.params, [key]: next}});}}/></label>)}
        <Button disabled={index === 0} onClick={() => move(index, -1)}>上移</Button>
        <Button disabled={index === config.steps.length - 1} onClick={() => move(index, 1)}>下移</Button>
        <Button danger onClick={() => change({...config, steps: config.steps.filter((_, i) => i !== index)})}>删除步骤</Button>
      </Space>
    </Card>)}
    <Space wrap style={{marginTop: 8}}>
      <Select aria-label="已保存滤波方案" placeholder="加载已保存方案" allowClear style={{width: 200}} value={presetId} options={presets.data?.map(row => ({value: row.id, label: row.name}))} onChange={id => {
        setPresetId(id); const row = presets.data?.find(item => item.id === id); if (row) {setName(row.name); change(row.filter_config);}
      }}/>
      <Input aria-label="滤波方案名称" placeholder="方案名称" style={{width: 160}} value={name} onChange={event => setName(event.target.value)}/>
      <Button loading={busy} disabled={!name.trim()} onClick={() => save(false)}>{presetId ? '另存方案' : '保存方案'}</Button>
      <Popconfirm title="更新此方案？已有任务和模型快照保持不变。" onConfirm={() => save(true)}><Button disabled={!presetId || !name.trim() || busy}>更新方案</Button></Popconfirm>
      <Popconfirm title="删除保存的方案？已有任务和模型快照保持不变。" onConfirm={() => act(async () => {await deleteFilterPreset(presetId!); setPresetId(undefined); await qc.invalidateQueries({queryKey: ['filterPresets']});})}><Button danger disabled={!presetId || busy}>删除方案</Button></Popconfirm>
      <Button loading={busy} onClick={exportConfig}>导出 JSON</Button>
      <Upload accept=".json,application/json" showUploadList={false} beforeUpload={async file => {
        setBusy(true);
        try {
          let parsed; try {parsed = JSON.parse(await file.text());} catch {throw new Error('文件不是有效 JSON');}
          if (!parsed || typeof parsed !== 'object' || !parsed.filter_config) throw new Error('JSON 必须包含 filter_config');
          const row = await importFilterPreset({name: parsed.name || file.name.replace(/\.json$/i, ''), filter_config: parsed.filter_config});
          setName(row.name); setPresetId(row.id); change(row.filter_config); await qc.invalidateQueries({queryKey: ['filterPresets']}); message.success('方案已导入并加载');
        } catch (error) {message.error(error instanceof Error ? error.message : '配置导入失败');} finally {setBusy(false);}
        return false;
      }}><Button loading={busy}>导入 JSON</Button></Upload>
    </Space>
  </Card>;
}
