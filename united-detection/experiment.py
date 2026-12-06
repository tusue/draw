"""Run the shared N_TC forecasting experiment on the project recordings."""
import argparse
import codecs
import csv
from io import StringIO
import json
from pathlib import Path
import sys
import signal

import numpy as np
import pandas as pd
import torch
from torch.nn import functional as F
from torch.utils.data import Dataset, DataLoader

from models import Forecaster

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'draw'))
from backend.conditions import classify, HEALTH_PHASES
from backend.csv_columns import CSV_SUFFIXES, read_column_map

WINDOW, RATE, SEED = 256, 16, 42
PHASE_WEIGHTS = {phase: 2 if i < 2 else 1 for i, phase in enumerate(HEALTH_PHASES)}
CHANNELS = ('N_TC', 'K1', 'K2')
MODELS = ('TCN', 'TCN+Transformer', 'TCN+Transformer+CL')


def telemetry_files(directory):
    if not directory.exists():
        return []
    return sorted(path for path in directory.iterdir()
                  if path.is_file() and path.suffix.lower() in CSV_SUFFIXES)


def read_telemetry(path, encoding):
    raw = path.read_bytes()
    if encoding != 'auto':
        candidates = (encoding,)
    elif raw.startswith((codecs.BOM_UTF32_LE, codecs.BOM_UTF32_BE)):
        candidates = ('utf-32',)
    elif raw.startswith((codecs.BOM_UTF16_LE, codecs.BOM_UTF16_BE)):
        candidates = ('utf-16',)
    else:
        candidates = ('utf-8-sig', 'gb18030')
    for candidate in candidates:
        try:
            text = raw.decode(candidate)
        except UnicodeDecodeError:
            continue
        if '\x00' in text:
            continue
        header = StringIO(text).readline()
        delimiter = max((',', '\t', ';'), key=lambda sep: len(next(csv.reader([header], delimiter=sep), [])))
        return pd.read_csv(StringIO(text), sep=delimiter)
    raise ValueError(f'{path.name}: cannot decode telemetry; specify --encoding for this dataset')


def load(path, column_map=None, encoding='auto', multivariate=True):
    frame = read_telemetry(path, encoding)
    if column_map is not None:
        missing = set(column_map) - set(frame.columns)
        if missing:
            raise ValueError(f'{path.name}: missing input columns: {", ".join(sorted(missing))}')
        displaced = [target for source, target in column_map.items()
                     if source != target and target not in column_map]
        frame = frame.drop(columns=displaced, errors='ignore').rename(columns=column_map)
    result = classify(path, frame, RATE, allow_other_names=True)
    if not result or 'phase' not in result:
        raise ValueError(f'{path.name}: {result}')
    labels = np.full(len(frame), -1, dtype=np.int8)
    for span in result['phase']:
        if span['label'] in HEALTH_PHASES:
            labels[span['start']:span['end'] + 1] = HEALTH_PHASES.index(span['label'])
    times = pd.to_timedelta(frame['T'], errors='coerce').dt.total_seconds().to_numpy()
    delta = np.diff(times)
    delta[delta < -43200] += 86400
    gap = ~(np.abs(delta - 1/RATE) <= .002)
    first_time = next(iter(times[np.isfinite(times)]), np.nan)
    seconds = times - first_time
    seconds = np.where(seconds < -43200, seconds + 86400, seconds)
    measurements = frame[list(CHANNELS)] if multivariate else frame[['N_TC']]
    raw = measurements.apply(pd.to_numeric, errors='coerce').to_numpy(dtype=np.float32)
    if not multivariate:
        raw = raw[:, 0]
    valid = np.isfinite(times) & (labels >= 0)
    valid &= np.isfinite(raw).all(axis=1) if multivariate else np.isfinite(raw)
    boundary = gap | (labels[1:] != labels[:-1]) | (valid[1:] != valid[:-1])
    edges = np.r_[0, np.flatnonzero(boundary) + 1, len(raw)]
    rows = np.concatenate([np.arange(a + WINDOW, b) for a, b in zip(edges[:-1], edges[1:])
                           if b - a > WINDOW and valid[a]] or [np.empty(0, dtype=int)])
    return dict(name=path.name, raw=raw, labels=labels, seconds=seconds,
                times=frame['T'].to_numpy(), spans=[s for s in result['phase'] if s['label'] in HEALTH_PHASES], rows=rows, valid=valid)


class Windows(Dataset):
    def __init__(self, records, stride=1):
        self.records = records
        rows = [rec['rows'][::stride] for rec in records]
        self.rows = np.concatenate(rows) if rows else np.empty(0, dtype=np.int64)
        self.files = np.repeat(np.arange(len(rows), dtype=np.int32), [len(group) for group in rows])

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        i, row = int(self.files[index]), int(self.rows[index])
        values = self.records[i]['values']
        return values[row-WINDOW:row], values[row], i, row


def save_checkpoint(payload, path):
    temporary = path.with_suffix(path.suffix + '.tmp')
    torch.save(payload, temporary)
    temporary.replace(path)


@torch.inference_mode()
def evaluate(model, loader, device, stage):
    model.eval()
    size = len(loader.dataset)
    print(f'  {stage}: scoring {size:,} points', flush=True)
    errors = np.empty((size, 6) if model.multivariate else size, dtype=np.float32)
    offset = 0
    next_report = 100_000
    for x, y, _, _ in loader:
        x, y = x.to(device), y.to(device)
        residual = y - model(x)
        if model.multivariate:
            current = torch.cat((x[:, 1:], y[:, None]), dim=1)
            cross = [model.cross_prediction(current, torch.full((len(y),), i, device=device))
                     for i in range(3)]
            residual = torch.cat((residual, y - torch.stack(cross, dim=1)), dim=1)
        else:
            residual = residual.abs()
        batch = residual.cpu().numpy()
        errors[offset:offset + len(batch)] = batch
        offset += len(batch)
        if offset >= next_report:
            print(f'  {stage}: {offset:,}/{size:,} points', flush=True)
            next_report += 100_000
    print(f'  {stage}: complete', flush=True)
    return errors


def train(model, train_set, args, device, checkpoint_path, identity):
    shuffle = torch.Generator().manual_seed(SEED)
    loader = DataLoader(train_set, args.batch_size, shuffle=True, generator=shuffle)
    optimizer = torch.optim.AdamW(model.parameters(), lr=.001)
    rng = torch.Generator(device=device).manual_seed(SEED + 1)
    completed, stale, best_loss, best = 0, 0, float('inf'), None
    if args.resume and checkpoint_path.exists():
        state = torch.load(checkpoint_path, map_location='cpu', weights_only=True)
        if state['identity'] != identity:
            raise ValueError(f'Checkpoint does not match current training inputs: {checkpoint_path}')
        completed, stale = state['epoch'], state['stale']
        best_loss, best = state['best_loss'], state['best_weights']
        model.load_state_dict(state['weights'])
        optimizer.load_state_dict(state['optimizer'])
        shuffle.set_state(state['shuffle_rng'])
        rng.set_state(state['augmentation_rng'])
        print(f'  resumed from epoch {completed}', flush=True)
    for epoch in range(completed, args.epochs):
        if stale >= 3:
            break
        model.train()
        total = torch.zeros((), device=device)
        seen, next_report = 0, 100_000
        for x, y, files, rows in loader:
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device.type, dtype=torch.bfloat16, enabled=args.bf16):
                prediction_loss = F.huber_loss(model(x), y)
                loss = prediction_loss
                if model.multivariate:
                    normal = (files < args.normal_count).to(device)
                    current = torch.cat((x[:, 1:], y[:, None]), dim=1)
                    hidden = torch.randint(3, (len(x),), generator=rng, device=device)
                    expected = model.cross_prediction(current, hidden)
                    actual = y.gather(1, hidden[:, None]).squeeze(1)
                    cross_loss = F.huber_loss(expected, actual, reduction='none')
                    loss = loss + (cross_loss * normal).sum() / normal.sum().clamp_min(1)
                selection_loss = loss
                if model.project is not None:
                    loss = loss + .1 * model.contrastive_loss(x, files.to(device), rows.to(device), rng)
            loss.backward()
            optimizer.step()
            total += selection_loss.detach() * len(x)
            seen += len(x)
            if seen >= next_report:
                print(f'  epoch {epoch+1}: {seen:,}/{len(train_set):,} windows', flush=True)
                next_report += 100_000
        metric = float(total) / len(train_set)
        if not np.isfinite(metric):
            raise RuntimeError('Training Huber loss is not finite')
        weights = {key: tensor.detach().cpu() for key, tensor in model.state_dict().items()}
        if metric < best_loss:
            best_loss, stale = metric, 0
            best = {key: tensor.clone() for key, tensor in weights.items()}
        else:
            stale += 1
        save_checkpoint(dict(identity=identity, epoch=epoch+1, stale=stale, best_loss=best_loss,
                             weights=weights, best_weights=best, optimizer=optimizer.state_dict(),
                             shuffle_rng=shuffle.get_state(), augmentation_rng=rng.get_state()),
                        checkpoint_path)
        print(f'  epoch {epoch+1}: train prediction loss {metric:.9g} | checkpoint saved | patience {stale}/3',
              flush=True)
        if stale == 3:
            print(f'  early stop at epoch {epoch+1}', flush=True)
    model.load_state_dict(best)


def combine_channels(residuals, labels, scales):
    scores = np.full(len(labels), np.nan, dtype=np.float32)
    for code, phase in enumerate(HEALTH_PHASES):
        if phase in scales:
            mask = labels == code
            scores[mask] = (np.abs(residuals[mask]) / scales[phase]).max(axis=1)
    return scores


def phase_errors(records, errors):
    offset = 0
    for rec in records:
        rows = rec['rows']
        values = errors[offset:offset + len(rows)]
        offset += len(rows)
        for code, phase in enumerate(HEALTH_PHASES):
            mask = (rec['labels'][rows] == code) & np.isfinite(values)
            count = int(mask.sum())
            yield dict(file=rec['name'], phase=phase, count=count,
                       p99=float(np.quantile(values[mask], .99)) if count else None,
                       present=bool(np.any(rec['labels'] == code)))


def score(details, baseline):
    totals = {}
    for item in details:
        p99, ref = item['p99'], baseline.get(item['phase'])
        item['baseline'] = ref
        item['score'] = p99 / max(ref, 1e-6) if p99 is not None and ref is not None else None
        item['status'] = ('工况未出现' if not item['present'] else
                          '无有效预测点' if p99 is None else
                          '无正常训练基线' if ref is None else '已评分')
        item['weight'] = PHASE_WEIGHTS[item['phase']]
        item['weighted_score'] = item['weight'] * item['score'] if item['score'] is not None else None
        totals.setdefault(item['file'], []).append(item)
    results = {}
    for name, items in totals.items():
        valid = [item for item in items if item['score'] is not None]
        top = max(valid, key=lambda item: item['weighted_score']) if valid else None
        total_weight = sum(item['weight'] for item in valid)
        results[name] = dict(score=sum(item['weighted_score'] for item in valid) / total_weight
                                   if total_weight else None,
                             total_weight=total_weight,
                             top_phase=top['phase'] if top else None,
                             coverage=f'{len(valid)}/{len(HEALTH_PHASES)}')
    return results


def plot_sample(rec, curves, results, output):
    from matplotlib import pyplot as plt
    plt.rcParams['font.sans-serif'] = ['Microsoft YaHei', 'SimHei', 'Noto Sans CJK JP', 'DejaVu Sans']
    fig, axes = plt.subplots(1 + len(curves), 1, sharex=True, figsize=(14, 9))
    seconds = rec['seconds']
    rpm = rec['raw'][:, 0] if rec['raw'].ndim == 2 else rec['raw']
    axes[0].plot(seconds, np.where(rec['valid'], rpm, np.nan), lw=.6)
    axes[0].set_ylabel('N_TC')
    for span in rec['spans']:
        phase = span['label']
        if phase not in HEALTH_PHASES:
            continue
        start, end = seconds[[span['start'], span['end']]]
        if not np.isfinite([start, end]).all():
            continue
        code = HEALTH_PHASES.index(phase)
        for axis in axes:
            axis.axvspan(start, end, color=f'C{code}', alpha=.12)
        axes[0].annotate(str(code + 1), ((start+end)/2, .92),
                         xycoords=('data', 'axes fraction'), ha='center')
        for axis, model in zip(axes[1:], curves):
            if results[model][rec['name']]['top_phase'] == phase:
                axis.axvspan(start, end, color=f'C{code}', alpha=.32)
    for axis, model in zip(axes[1:], curves):
        trace = np.full(len(seconds), np.nan)
        trace[rec['rows']] = curves[model]
        axis.plot(seconds, trace, lw=.6)
        axis.set_ylabel('异常分')
        axis.set_title(model, loc='left')
    axes[-1].set_xlabel('记录开始后秒数')
    fig.suptitle(rec['name'] + '\n' + '   '.join(f'{i+1} {p}' for i, p in enumerate(HEALTH_PHASES)))
    fig.tight_layout()
    fig.savefig(output, dpi=150)
    plt.close(fig)


def calibrated_threshold(normal_scores, abnormal_scores):
    normal = [row['score'] for row in normal_scores.values() if row['score'] is not None]
    abnormal = [row['score'] for row in abnormal_scores.values() if row['score'] is not None]
    if not normal:
        return None
    if not abnormal:
        return max(normal)
    return max({0.0, *normal, *abnormal}, key=lambda t: (
        sum(s <= t for s in normal) / len(normal) + sum(s > t for s in abnormal) / len(abnormal),
        t,
    ))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--train-only', action='store_true')
    mode.add_argument('--checkpoints', type=Path, help='Score data/test without training')
    mode.add_argument('--train-all', action='store_true',
                      help='Fit on all valid normal and abnormal windows without a holdout')
    parser.add_argument('--models', choices=MODELS, nargs='+', default=MODELS)
    parser.add_argument('--calibrate-abnormal', action='store_true',
                        help='Use labeled abnormal files to select the alarm threshold')
    parser.add_argument('--data', type=Path, default=ROOT / 'data')
    parser.add_argument('--output', type=Path, default=Path(__file__).parent / 'weighted-results')
    parser.add_argument('--column-map', type=Path, help='JSON mapping from canonical names to input headers')
    parser.add_argument('--encoding', default='auto', help='Auto-detect UTF-8, UTF-16/32 BOM and GB18030; override e.g. big5 or cp1252')
    parser.add_argument('--epochs', type=int, default=30)
    parser.add_argument('--batch-size', type=int, default=64)
    parser.add_argument('--eval-batch-size', type=int)
    parser.add_argument('--resume', action='store_true',
                        help='Resume training from epoch checkpoints in --output')
    parser.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    parser.add_argument('--bf16', action='store_true', help='Use CUDA BF16 mixed precision')
    args = parser.parse_args()
    if args.epochs < 1 or args.batch_size < 2:
        parser.error('epochs must be positive and batch-size must be at least 2')
    if args.resume and args.checkpoints:
        parser.error('--resume is for training only')
    device = torch.device(args.device)
    eval_batch = args.eval_batch_size if args.eval_batch_size is not None else (
        min(args.batch_size, 16) if device.type == 'cpu' else args.batch_size)
    if eval_batch < 1:
        parser.error('--eval-batch-size must be positive')
    if device.type == 'cuda' and not torch.cuda.is_available():
        parser.error('CUDA unavailable; check the NVIDIA driver and Docker GPU access')
    if args.bf16 and (device.type != 'cuda' or not torch.cuda.is_bf16_supported()):
        parser.error('--bf16 requires CUDA BF16 support')
    if device.type == 'cpu':
        torch.set_num_threads(min(torch.get_num_threads(), 4))
    normal = telemetry_files(args.data / 'normal')
    test_paths = telemetry_files(args.data / 'test')
    abnormal = telemetry_files(args.data / 'abnormal') if args.calibrate_abnormal or args.train_all else []
    if args.checkpoints and args.calibrate_abnormal:
        parser.error('--calibrate-abnormal is only available during training')
    if (args.calibrate_abnormal or args.train_all) and not abnormal:
        parser.error('This mode requires CSV or TXT files in data/abnormal')
    if args.checkpoints and not test_paths:
        parser.error('Inference requires CSV or TXT files in data/test')
    if not args.checkpoints and not normal:
        parser.error('No normal training CSV or TXT files found')
    if args.checkpoints and args.checkpoints.resolve() == args.output.resolve():
        parser.error('Use a separate output directory for inference')
    paths = dict(train=[] if args.checkpoints else normal + (abnormal if args.train_all else []),
                 calibration=[] if args.train_all else abnormal,
                 test=[] if args.train_only or args.train_all else test_paths)
    column_map = read_column_map(args.column_map) if args.column_map else None
    multivariate = True
    if args.checkpoints:
        formats = {tuple(torch.load(args.checkpoints / f'model-{MODELS.index(name)+1}.pt',
                                    map_location='cpu', weights_only=True).get('channels', ['N_TC']))
                   for name in args.models}
        if len(formats) != 1 or next(iter(formats)) not in {CHANNELS, ('N_TC',)}:
            raise ValueError('Choose checkpoints with matching input channels')
        multivariate = formats == {CHANNELS}
    args.normal_count = len(normal)
    records = {split: [load(path, column_map, args.encoding, multivariate) for path in files]
               for split, files in paths.items()}
    if not args.checkpoints:
        finite = np.concatenate([rec['raw'][rec['valid']] for rec in records['train'][:len(normal)]])
        mean = finite.mean(axis=0, dtype=np.float64).tolist()
        scale = finite.std(axis=0, dtype=np.float64).tolist()
        if not np.isfinite([mean, scale]).all() or np.any(np.asarray(scale) <= 0):
            raise ValueError('Invalid normal training channel statistics')
        for group in records.values():
            for rec in group:
                rec['values'] = ((rec['raw'] - mean) / scale).astype(np.float32)
    else:
        mean = scale = None
    stride = 1 if args.train_all else 16
    train_set = Windows(records['train'], stride=stride)
    sets = {split: Windows(group) for split, group in records.items()}
    args.output.mkdir(parents=True, exist_ok=True)
    output = args.output

    def write_json(name, payload):
        (output / name).write_text(json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False),
                                   encoding='utf-8')

    write_json('split.json', dict(channels=list(CHANNELS) if multivariate else ['N_TC'], phases=list(HEALTH_PHASES), seed=SEED, epochs=args.epochs, mean=mean, scale=scale,
                                device=str(device), batch_size=args.batch_size, train_all=args.train_all, bf16=args.bf16,
                                training_stride=stride, training_windows=len(train_set),
                                training_windows_by_file=[
                                    dict(file=path.relative_to(args.data).as_posix(),
                                         windows=len(rec['rows'][::stride]))
                                    for path, rec in zip(paths['train'], records['train'])
                                ],
                                aggregation='weighted_mean', phase_weights=PHASE_WEIGHTS,
                                files={s: [p.relative_to(args.data).as_posix() for p in files]
                                       for s, files in paths.items()}))
    write_json('phases.json', {rec['name']: rec['spans'] for group in records.values() for rec in group})
    test = records['test']
    sample = test[0] if test else None
    file_rows = {rec['name']: dict(file=rec['name'], label='test')
                 for rec in test}
    details, summaries, sample_curves, model_results = [], {}, {}, {}
    if not args.checkpoints and not len(train_set):
        raise ValueError('No usable training windows')
    points = pd.concat([
        pd.DataFrame(dict(file=rec['name'], row=rec['rows'], time=rec['times'][rec['rows']],
                          elapsed_seconds=rec['seconds'][rec['rows']],
                          phase=[HEALTH_PHASES[i] if i >= 0 else '' for i in rec['labels'][rec['rows']]]))
        for rec in test
    ], ignore_index=True) if test else None
    print(f'Training windows: {len(train_set):,} from {len(paths["train"])} files', flush=True)
    for name in dict.fromkeys(args.models):
        index = MODELS.index(name)
        print(f'{name} ({device})', flush=True)
        torch.manual_seed(SEED)
        model = Forecaster(WINDOW, transformer=index > 0, contrastive=index == 2, multivariate=multivariate).to(device)
        checkpoint_name = f'model-{index+1}.pt'
        if args.checkpoints:
            checkpoint = torch.load(args.checkpoints / checkpoint_name, map_location='cpu', weights_only=True)
            if (checkpoint['model'] != name or checkpoint['window'] != WINDOW
                    or checkpoint.get('phase_weights') != PHASE_WEIGHTS):
                raise ValueError(f'Incompatible model or scoring configuration: {checkpoint_name}')
            channel_scales = checkpoint.get('channel_scales', {})
            model.load_state_dict(checkpoint['weights'])
            for rec in test:
                rec['values'] = ((rec['raw'] - checkpoint['mean']) / checkpoint['scale']).astype(np.float32)
            baseline, threshold = checkpoint['baseline'], checkpoint['threshold']
            reference_scores, abnormal_scores = {}, {}
            threshold_source = checkpoint.get('threshold_source', 'normal_training_max')
        else:
            identity = dict(model=name, window=WINDOW, mean=mean, scale=scale, device=device.type,
                            batch_size=args.batch_size,
                            files=[(path.name, path.stat().st_size, path.stat().st_mtime_ns)
                                   for path in paths['train']],
                            column_map=column_map, encoding=args.encoding)
            if args.train_all:
                identity.update(stride=stride, train_all=True)
            if args.bf16:
                identity['bf16'] = True
            train(model, train_set, args, device, output / f'training-{index+1}.pt', identity)
            train_errors = evaluate(model, DataLoader(sets['train'], eval_batch), device,
                                    'in-sample scoring' if args.train_all else 'normal calibration')
            channel_scales = {}
            if multivariate:
                labels = np.concatenate([rec['labels'][rec['rows']] for rec in records['train']])
                n = sum(len(rec['rows']) for rec in records['train'][:len(normal)])
                for code, phase in enumerate(HEALTH_PHASES):
                    selected = train_errors[:n][labels[:n] == code]
                    if len(selected):
                        channel_scales[phase] = np.maximum(np.quantile(np.abs(selected), .99, axis=0), 1e-6).tolist()
                train_errors = combine_channels(train_errors, labels, channel_scales)
            training_details = list(phase_errors(records['train'], train_errors))
            normal_detail_count = len(normal) * len(HEALTH_PHASES)
            references = training_details[:normal_detail_count]
            baseline = {}
            for phase in HEALTH_PHASES:
                values = [r['p99'] for r in references if r['phase'] == phase and r['p99'] is not None]
                if values:
                    baseline[phase] = float(np.median(values))
            reference_scores = score(references, baseline)
            abnormal_scores = {}
            if args.train_all:
                abnormal_scores = score(training_details[normal_detail_count:], baseline)
            elif len(sets['calibration']):
                residuals = evaluate(model, DataLoader(sets['calibration'], eval_batch), device,
                                     'abnormal calibration')
                if multivariate:
                    labels = np.concatenate([rec['labels'][rec['rows']] for rec in records['calibration']])
                    residuals = combine_channels(residuals, labels, channel_scales)
                abnormal_scores = score(list(phase_errors(records['calibration'], residuals)), baseline)
            threshold = calibrated_threshold(reference_scores, abnormal_scores)
            threshold_source = ('labeled_calibration' if any(r['score'] is not None for r in abnormal_scores.values())
                                else 'normal_training_max')
            if args.train_all:
                threshold_source = f'in_sample_{threshold_source}'
            save_checkpoint(dict(weights={key: tensor.cpu() for key, tensor in model.state_dict().items()},
                            model=name, window=WINDOW, channels=list(CHANNELS), channel_scales=channel_scales, mean=mean, scale=scale,
                            baseline=baseline, threshold=threshold, phase_weights=PHASE_WEIGHTS,
                            threshold_source=threshold_source), output / checkpoint_name)
        if points is not None:
            test_errors = (evaluate(model, DataLoader(sets['test'], eval_batch), device, 'test inference')
                           if len(sets['test']) else np.empty(0))
            if multivariate:
                test_errors = test_errors.reshape(-1, 6)
                labels = np.concatenate([rec['labels'][rec['rows']] for rec in test])
                actual = np.concatenate([rec['raw'][rec['rows']] for rec in test])
                scales = checkpoint['scale'] if args.checkpoints else scale
                for i, channel in enumerate(CHANNELS):
                    points[channel] = actual[:, i]
                    for j, task in enumerate(('joint', 'cross')):
                        residual = test_errors[:, 3*j+i] * scales[i]
                        points[f'{name}_{task}_{channel}_residual'] = residual
                        points[f'{name}_{task}_{channel}_expected'] = actual[:, i] - residual
                test_errors = combine_channels(test_errors, labels, channel_scales)
            current = list(phase_errors(test, test_errors))
            result = score(current, baseline)
            model_results[name] = result
            points[name] = test_errors
            sample_curves[name] = points.loc[points['file'] == sample['name'], name].to_numpy()
            details.extend(dict(model=name, **row) for row in current)
            for filename, row in result.items():
                value = row['score']
                row['alarm'] = value > threshold if value is not None and threshold is not None else None
                file_rows[filename].update({f'{name}_{key}': val for key, val in row.items()})
                file_rows[filename][f'{name}_threshold'] = threshold
        summaries[name] = dict(threshold=threshold, threshold_source=threshold_source,
                               baseline=baseline, training_scores=reference_scores,
                               abnormal_calibration_scores=abnormal_scores, test_files=len(test))
    write_json('summary.json', summaries)
    if points is not None:
        pd.DataFrame(file_rows.values()).to_csv(output / 'file_scores.csv', index=False, encoding='utf-8-sig')
        pd.DataFrame(details).to_csv(output / 'phase_scores.csv', index=False, encoding='utf-8-sig')
        points.to_csv(output / 'point_errors.csv', index=False, encoding='utf-8-sig')
        plot_sample(sample, sample_curves, model_results, output / 'sample.png')
    else:
        print('Saved models and calibration; no test inference performed.', flush=True)


def interrupt(signum, frame):
    raise KeyboardInterrupt


if __name__ == '__main__':
    signal.signal(signal.SIGTERM, interrupt)
    try:
        main()
    except KeyboardInterrupt:
        print('Interrupted. Completed epochs can be resumed from their saved checkpoints.', flush=True)
        sys.exit(130)
