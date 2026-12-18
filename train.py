# -*- coding: utf-8 -*-
"""365天在线无梯度预热、365天完整反传、冻结验证和密集SWAD平均。"""
from contextlib import contextmanager
import hashlib
import json
import math
import os
import random
import time
from uuid import uuid4

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import torch
from torch.utils.checkpoint import checkpoint
from tqdm import tqdm

import config as cfg
from data import ProtocolError, WindowSampler, static_transform
from models import DPLModel, legacy


def signature(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False, default=str).encode()).hexdigest()


@contextmanager
def atomic(destination):
    destination.parent.mkdir(parents=True, exist_ok=True)
    tmp = destination.with_name(f".{destination.name}.{uuid4().hex}.tmp")
    try:
        yield tmp
        os.replace(tmp, destination)
    finally:
        tmp.unlink(missing_ok=True)


@contextmanager
def process_lock(path):
    """防止同一生产目录被两个进入点同时更新，进程退出后由系统解锁。"""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a+b") as handle:
        handle.seek(0)
        if os.name == "nt":
            import msvcrt
            try:
                msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
            except OSError as exc:
                raise ProtocolError(f"同类运行正在写入结果 {path}") from exc
        else:
            import fcntl
            try:
                fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except OSError as exc:
                raise ProtocolError(f"同类运行正在写入结果 {path}") from exc
        yield


def publish(path, data):
    with atomic(path) as tmp:
        if path.suffix == ".json":
            tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
        elif path.suffix == ".pt":
            torch.save(data, tmp)
        elif path.suffix == ".csv":
            pd.DataFrame(data).to_csv(tmp, index=False, encoding="utf-8-sig")
        elif path.suffix == ".parquet":
            frame = pd.DataFrame(data)
            frame = frame.astype({n: np.float32 for n in frame.select_dtypes(include=["float64"])})
            table = pa.Table.from_pandas(frame, preserve_index=False)
            pq.write_table(table, tmp, compression="zstd", compression_level=3)
            if pq.ParquetFile(tmp).metadata.num_rows != len(frame):
                raise IOError(f"Parquet 写入行数核验失败 {path}")
        else:
            raise ValueError(f"无法保存 {path}")




def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def pack(assets, basins, scaler, parameters, device):
    x = np.stack([b.x for b in basins])
    attr = static_transform(assets, [b.static for b in basins])
    forcing = x[:, :, :4].astype(np.float64)
    params = np.asarray(parameters, np.float64)
    if (params.shape != (len(basins), 15) or not np.isfinite(params).all() or
            np.any((params < assets.bounds[:, 0]) | (params > assets.bounds[:, 1]))):
        raise ProtocolError("推理参数维数或边界不合法")
    coefficients = np.column_stack((params, [b.cover for b in basins]))
    if scaler:
        mean = np.asarray(scaler["dynamic"]["mean"], np.float32)
        std = np.maximum(np.asarray(scaler["dynamic"]["std"], np.float32), 1e-6)
        x = (x-mean)/std
        m, s = (np.array([scaler["static"][part][n] for n in assets.features]) for part in ("mean", "std"))
        attr = (attr-m)/s
    return tuple(torch.from_numpy(a).to(device) for a in (x, attr.astype(np.float32), forcing, coefficients))




def detach(state):
    if state is None or torch.is_tensor(state):
        return None if state is None else state.detach()
    return tuple(detach(piece) for piece in state)




def fit_scale(assets, basins, train_slice):
    count = sum(len(b.x[train_slice]) for b in basins)
    mean = sum(b.x[train_slice].sum(0, dtype=np.float64) for b in basins) / count
    std = np.sqrt(sum(np.square(b.x[train_slice] - mean).sum(0) for b in basins) / count)
    raw = static_transform(assets, [b.static for b in basins])
    center = raw.mean(0)
    spread = np.maximum(raw.std(0), 1e-6)
    spread[raw.std(0) < 1e-6] = 1.
    knots = np.quantile((raw - center) / spread, np.linspace(0, 1, cfg.PLE_BINS + 1), axis=0).T
    return {'static': {'mean': dict(zip(assets.features, center.tolist())),
                       'std': dict(zip(assets.features, spread.tolist()))},
            'dynamic': {'mean': mean.tolist(), 'std': std.tolist()},
            'ple': {'knots': knots.tolist(), 'bins': cfg.PLE_BINS, 'embedding_dim': cfg.STATIC_DIM,
                    'features': list(assets.features), 'noise_std': cfg.STATIC_NOISE, 'dropout': cfg.STATIC_DROPOUT},
            'train_ids': [b.station for b in basins], 'train_period': list(assets.train)}


def build_inputs(assets, basins, scaler, device, end):
    # 按日期截取气象和观测，逐批按需展开窗口。
    x = np.stack([b.x[:end] for b in basins])
    forcing = x[:, :, :4].astype(np.float64)
    mean = np.asarray(scaler['dynamic']['mean'], np.float32)
    std = np.maximum(np.asarray(scaler['dynamic']['std'], np.float32), 1e-6)
    x -= mean
    x /= std
    raw = static_transform(assets, [b.static for b in basins])
    m, sd = (np.array([scaler['static'][key][n] for n in assets.features]) for key in ('mean', 'std'))
    arrays = tuple(torch.from_numpy(a) for a in (x, ((raw - m) / sd).astype(np.float32), forcing,
                        np.asarray([b.cover for b in basins]), np.stack([b.q[:end] for b in basins])))
    required = sum(a.numel() * a.element_size() for a in arrays)
    if device.type == 'cuda' and torch.cuda.mem_get_info()[0] > required + 6 * 1024**3:
        return tuple(a.to(device) for a in arrays)
    return arrays


def to_device(value, device):
    if device.type == 'cuda' and value.device.type == 'cpu':
        return value.pin_memory().to(device, non_blocking=True)
    return value.to(device)


def window_inputs(arrays, ids, starts, device):
    index = torch.as_tensor(ids, device=arrays[0].device)
    offsets = torch.as_tensor(starts, device=index.device)[:, None]
    history = offsets + torch.arange(-cfg.WARMUP_DAYS, cfg.SUPERVISION_DAYS, device=index.device)
    x, static, forcing, cover, q = arrays
    return tuple(to_device(a, device) for a in (x[index[:, None], history], static[index],
                        forcing[index[:, None], history], cover[index],
                        q[index[:, None], history[:, cfg.WARMUP_DAYS:]]))


def target_stats(obs):
    count = np.isfinite(obs).sum(1)
    if not np.all(count > 0):
        raise ProtocolError('训练站缺失全部径流')
    q30 = np.nanquantile(obs, .30, axis=1)
    return np.column_stack((np.nanstd(obs.astype(np.float64), axis=1), q30, count,
                            (obs <= q30[:, None]).sum(1))).astype(np.float32)


def nse_star_log_bias(prediction, raw_obs, stats, config, reference_days=None):
    """逐站损失。历史等价验收才传全期分母，正式窗口使用实际有效日数。"""
    prediction = prediction.float()
    valid = torch.isfinite(raw_obs)
    observations = torch.where(valid, raw_obs, 0.)
    prediction = torch.where(valid, prediction, 0.)
    error = prediction - observations
    std, q30, count, count_low = stats.T.unsqueeze(-1)
    low = valid & (observations <= q30)
    eps = config['loss_scale_eps']
    scaled = (error / (std + eps)).square()
    log_error = (prediction.log1p() - observations.log1p()).square()
    low_scaled = torch.where(low, scaled, 0.)
    if reference_days is None:
        count = valid.sum(1, keepdim=True)
        count_low = low.sum(1, keepdim=True)
        reference_days = raw_obs.shape[1]
    day_weight = reference_days / count.clamp_min(1)
    low_weight = reference_days / count_low.clamp_min(1)
    bias = error.sum(1) / (observations.sum(1) + eps * valid.sum(1)).clamp_min(eps)
    terms = ((scaled + config['loss_log_weight'] * log_error) * day_weight
             + config['loss_low_weight'] * low_scaled * low_weight)
    return terms.mean(1) + config['loss_bias_weight'] * bias.square()


def model_settings(assets, name):
    return assets.kcfg if name.endswith('LSTM') else assets.hcfg


def make_optimizer(model, config, fused=False):
    parameters = model.parameters()
    if model.kind == 'C77':
        no_decay = [model.parameter_net.global_latent, model.parameter_net.residual[-1].bias]
        identities = {id(parameter) for parameter in no_decay}
        parameters = [{'params': [parameter for parameter in model.parameters() if id(parameter) not in identities]},
                      {'params': no_decay, 'weight_decay': 0.}]
    return torch.optim.AdamW(parameters, lr=config['learning_rate'],
                             weight_decay=config['weight_decay'], fused=fused)


def step_scheduler(optimizer, peak):
    def ratio(completed):
        floor = cfg.MIN_LEARNING_RATE
        if completed <= cfg.WARMUP_UPDATES:
            return (floor + (peak - floor) * completed / cfg.WARMUP_UPDATES) / peak
        progress = min(1., (completed - cfg.WARMUP_UPDATES) / (cfg.MAX_UPDATES - cfg.WARMUP_UPDATES))
        return (floor + (peak - floor) * (1 + math.cos(math.pi * progress)) / 2) / peak

    return torch.optim.lr_scheduler.LambdaLR(optimizer, ratio)


def long_window(model, batch, segment_days, diagnostics=False, use_checkpoint=True):
    dynamic, raw_static, forcing, cover, _ = batch
    embedding = model.encode_static(raw_static)
    theta = model.theta(embedding)
    if theta is not None and theta.requires_grad and not theta.is_leaf:
        theta.retain_grad()
    cut = cfg.WARMUP_DAYS
    with torch.no_grad():
        warm_q, warm_trace, initial = model(dynamic[:, :cut], embedding.detach(), forcing[:, :cut], cover,
                                      diagnostics=diagnostics, theta=detach(theta))
    state = detach(initial)
    output, traces = [], []
    def forward_segment(x, static, weather, canopy, carry, parameters):
        return model(x, static, weather, canopy, carry, diagnostics, parameters)

    # 关闭重算时沿用前向分段，保持循环层和 Dropout 的调用顺序。
    days = segment_days or cfg.CHECKPOINT_DAYS
    for start in range(cut, dynamic.shape[1], days):
        stop = start + days
        args = dynamic[:, start:stop], embedding, forcing[:, start:stop], cover, state, theta
        if segment_days and use_checkpoint:
            q, trace, state = checkpoint(forward_segment, *args, use_reentrant=False, preserve_rng_state=True)
        else:
            q, trace, state = forward_segment(*args)
        output.append(q)
        if trace is not None:
            traces.append(trace)
    return torch.cat(output, 1), theta, state, initial, warm_trace, torch.cat(traces, 1) if traces else None, warm_q


class SWAD:
    """每个优化步取样。每轮保留一个可合并的均值及对应的连续步范围。"""

    def __init__(self):
        self.average = None
        self.pending = []
        self.threshold = None
        self.closed = False

    @staticmethod
    @torch.no_grad()
    def sample(current, model, step):
        values = [p.detach() for p in model.parameters()]
        if current is None:
            return dict(first=step, last=step, count=1, values=[v.clone() for v in values])
        current['last'] = step
        current['count'] += 1
        torch._foreach_lerp_(current['values'], values, 1 / current['count'])
        return current

    def merge(self, block):
        if self.average is None:
            self.average = block
            return
        count = self.average['count'] + block['count']
        torch._foreach_lerp_(self.average['values'], block['values'], block['count'] / count)
        self.average.update(last=block['last'], count=count)

    def update(self, block, loss):
        if self.closed:
            return
        block['loss'] = loss
        block['values'] = [v.cpu() for v in block['values']]
        if self.threshold is None:
            self.pending.append(block)
            if len(self.pending) < cfg.SWAD_CONVERGE:
                return
            if self.pending[0]['loss'] == min(row['loss'] for row in self.pending):
                self.threshold = self.pending[0]['loss'] * cfg.SWAD_RATIO
                self.merge(self.pending.pop(0))
                pending, self.pending = self.pending, []
                for item in pending:
                    self._after_convergence(item)
            else:
                self.pending.pop(0)
        else:
            self._after_convergence(block)

    def _after_convergence(self, block):
        self.pending.append(block)
        if block['loss'] <= self.threshold:
            for item in self.pending:
                self.merge(item)
            self.pending.clear()
        elif len(self.pending) >= cfg.SWAD_TOLERANCE:
            self.pending.clear()
            self.closed = True

    def status(self):
        info = {k: self.average[k] for k in ('first', 'last', 'count')} if self.average else {}
        return info | {'threshold': self.threshold, 'closed': self.closed,
                       'pending_epochs': len(self.pending), 'evaluation': 'Not evaluated'}


@torch.no_grad()
def validate(model, arrays, dates, basins, stats, config, device, label, batch_size=None):
    defaults = {'C77': cfg.C77_VALIDATION_BATCH, 'LSTM': cfg.LSTM_REPLAY_BATCH}
    batch_size = batch_size or defaults.get(model.kind, cfg.VALIDATION_BATCH)
    while True:
        try:
            return _validate_batches(model, arrays, dates, basins, stats, config, device, label, batch_size)
        except torch.OutOfMemoryError:
            if batch_size <= 1 or model.kind == 'LSTM' or getattr(model,'execution_frozen',False):
                raise
            batch_size //= 2
        torch.cuda.empty_cache()
        print(f'WARN {model.name} {label} validation batch fallback={batch_size}', flush=True)


@torch.no_grad()
def _validate_batches(model, arrays, dates, basins, stats, config, device, label, batch_size):
    from gpu_bench import assert_conservation, conservation_terms
    model.eval()
    first = int(np.searchsorted(dates, np.datetime64(cfg.VALIDATION[0])))
    stop = int(np.searchsorted(dates, np.datetime64(cfg.VALIDATION[1]), side='right'))
    rows, gate_days = [], 0
    gate_total = torch.zeros(7, dtype=torch.float64, device=device)
    gate_saturated = torch.zeros_like(gate_total)
    peak_daily, peak_cumulative = 0., 0.
    outside = np.zeros(len(model.assets.features), dtype=np.int64)
    for left in tqdm(range(0, len(basins), batch_size), desc=f'{model.name} {label}',
                     unit='batch', mininterval=5, leave=False, disable=None):
        group = slice(left, left + batch_size)
        x, static, forcing, cover, obs = (to_device(a[group], device) for a in arrays)
        embedding = model.encode_static(static)
        theta, carry, predictions = model.theta(embedding), None, []
        limits = model.static_encoder.knots
        outside += ((static < limits[:, 0]) | (static > limits[:, -1])).sum(0).cpu().numpy()
        absolute = cover.new_zeros(len(cover))
        batch_daily = absolute.new_zeros(())
        invalid = torch.zeros((), dtype=torch.bool, device=device)
        physics = model.kind != 'LSTM'
        boundaries = sorted({0, first, stop, *range(0, stop, cfg.INFERENCE_CHUNK)})
        for start, end in zip(boundaries[:-1], boundaries[1:]):
            pred, trace, carry = model(x[:, start:end], embedding, forcing[:, start:end], cover,
                                       carry, physics, theta, capture_candidates=False)
            if physics:
                residual, bad = conservation_terms(model, forcing[:, start:end], pred, trace)
                magnitude = residual.abs()
                invalid |= bad
                batch_daily = torch.maximum(batch_daily, magnitude.max())
                absolute += magnitude.sum(1)
            if end > first:
                cut = max(first - start, 0)
                predictions.append(pred[:, cut:])
                if model.kind == 'HydroMoE':
                    gate = 1 - trace[:, cut:, 15:22]
                    gate_total += gate.sum((0, 1))
                    gate_saturated += ((gate <= .01) | (gate >= .99)).sum((0, 1))
                    gate_days += gate.shape[0] * gate.shape[1]
        if physics:
            balance = assert_conservation(invalid, batch_daily, absolute)
            peak_daily = max(peak_daily, balance['daily'])
            peak_cumulative = max(peak_cumulative, balance['cumulative_absolute'])
        pred = torch.cat(predictions, 1)
        obs = obs[:, first:stop]
        loss = nse_star_log_bias(pred, obs, to_device(stats[group], device), config).cpu().numpy()
        observed = obs.cpu().numpy()
        metrics = legacy(cfg.KNOWLEDGE, 'evaluate').score(pred.cpu().numpy(), observed)
        # 保留原逐站评分对常量径流的显式NA规则。
        constant = np.nanmax(observed, axis=1) == np.nanmin(observed, axis=1)
        for key in ('NSE', 'KGE'):
            metrics[key][constant] = np.nan
        rows.append(pd.DataFrame(dict(station_id=[b.station for b in basins[group]],
                                     loss=loss, **metrics)).rename(columns={'Valid_Days': 'valid_days'}))
    frame = pd.concat(rows, ignore_index=True)
    eligible = frame.NSE.dropna()
    if eligible.empty:
        raise ProtocolError(f'{label} 全部验证NSE无定义')
    summary = dict(NSE=float(eligible.median()), KGE=float(frame.KGE.median()), loss=float(frame.loss.mean()),
                   positive=float((eligible > 0).mean()), negative=float((eligible < 0).mean()),
                   sites=len(frame), valid_NSE=len(eligible), daily_balance=peak_daily,
                   cumulative_balance=peak_cumulative, balance='PASS' if model.kind != 'LSTM' else 'NA')
    summary['static_outside'] = dict(zip(model.assets.features, (outside / len(frame)).tolist()))
    if gate_days:
        summary['physical_gate'] = (gate_total / gate_days).tolist()
        summary['gate_saturation'] = (gate_saturated / gate_days).tolist()
    return summary, frame


@torch.no_grad()
def parameter_summary(model, raw, previous=None):
    if model.parameter_net is None:
        return {}, None
    model.eval()
    embedding = model.encode_static(raw)
    latent = model.parameter_net.latent(embedding)
    theta = model.parameter_net(embedding).cpu().numpy()
    z = latent.sigmoid().cpu().numpy()
    result = {}
    for i, name in enumerate(model.assets.names):
        result[name] = dict(status='inactive' if name in model.inactive else 'active',
                            latent_p01=float(np.quantile(latent[:, i].cpu().numpy(), .01)),
                            latent_p99=float(np.quantile(latent[:, i].cpu().numpy(), .99)),
                            saturation=float(((z[:, i] <= cfg.BOUNDARY_FRACTION) |
                                              (z[:, i] >= 1 - cfg.BOUNDARY_FRACTION)).mean()),
                            transformed_p01_p99=float(np.diff(np.quantile(z[:, i], [.01, .99]))[0]),
                            change=float(np.mean(abs(theta[:, i] - previous[:, i]))) if previous is not None else 0.)
    return result, theta


def cycle_message(name, row):
    t = f'{row["temporal_NSE"]:.4f}/{row["temporal_KGE"]:.4f}'
    s = 'NA' if row['spatial_NSE'] == 'NA' else f'{row["spatial_NSE"]:.4f}/{row["spatial_KGE"]:.4f}'
    best = row['monitor_best_NSE']
    best = f'{best:.4f}@{row["monitor_best_step"]}' if np.isfinite(best) else 'NA'
    negative = row['spatial_negative']
    negative = f'{negative:.1%}' if isinstance(negative, float) else negative
    return (f'{name} | V{row["cycle"]:02d} {row["optimizer_steps"]}/{cfg.MAX_UPDATES} | '
            f'Loss {row["training_loss"]:.4f} | 时间 NSE/KGE {t} | 空间 {s} | Best {best} | '
            f'负NSE {negative} | Stale {row["early_stopping_stale"]}/{cfg.EARLY_STOP_VALIDATIONS} | '
            f'LR {row["learning_rate"]:.3g} | {row["total_seconds"]:.0f}s | {row["checkpoint_status"]}')


def print_physics(name, diagnostics, balance):
    if not diagnostics:
        return
    print(f'{name} | FP64守恒 {balance} | 以下为参数变换空间P01–P99、饱和率及物理单位梯度与改变量', flush=True)
    for begin in range(0, len(diagnostics), 5):
        values = list(diagnostics.items())[begin:begin + 5]
        cells = [f'{key} g={item["effective_gradient"]:.2g} Δ={item["change"]:.2g} '
                 f'宽={item["transformed_p01_p99"]:.1%} 饱={item["saturation"]:.1%}'
                 for key, item in values]
        print(' | '.join(cells), flush=True)


def training_gradients(model, arrays, stats, ids, starts, micro, segment, settings, device):
    """原训练站均损失。每个有效batch仅归一一次，再对所有梯度裁剪一次。"""
    loss_sum = torch.zeros((), device=device)
    theta_gradient = torch.zeros(15, device=device, dtype=torch.float64)
    for left in range(0, len(ids), micro):
        group = slice(left, left + micro)
        batch = window_inputs(arrays, ids[group], starts[group], device)
        prediction, theta, *_ = long_window(model, batch, segment)
        sample_stats = to_device(stats[ids[group]], device)
        loss = nse_star_log_bias(prediction, batch[-1], sample_stats, settings).sum() / len(ids)
        loss.backward()
        loss_sum += loss.detach()
        if theta is not None:
            if theta.grad is None:
                raise ProtocolError('物理参数梯度断开')
            theta_gradient += theta.grad.detach().abs().sum(0)
    torch.nn.utils.clip_grad_norm_(model.parameters(), settings['grad_clip'], error_if_nonfinite=True)
    return loss_sum, theta_gradient


def checkpoint_rng():
    return (torch.get_rng_state(), np.random.get_state(), random.getstate(), torch.cuda.get_rng_state_all())


def restore_rng(rng):
    torch.set_rng_state(rng[0])
    np.random.set_state(rng[1])
    random.setstate(rng[2])
    torch.cuda.set_rng_state_all(rng[3])


def fit(assets, name, basins, spatial, folder, acceptance, device, run_signature):
    folder.mkdir(parents=True, exist_ok=True)
    seed_all(cfg.SEED)
    dates = basins[0].dates
    sampler = WindowSampler(dates, len(basins))
    period = slice(sampler.first, sampler.stop)
    settings = model_settings(assets, name)
    scaler = fit_scale(assets, basins, period)
    if name.endswith('C77'):
        scaler['ple'].update(noise_std=0., dropout=0.)
    validation_end = int(np.searchsorted(dates, np.datetime64(cfg.VALIDATION[1]), side='right'))
    arrays = build_inputs(assets, basins, scaler, device, validation_end)
    obs_train = np.stack([b.q[period] for b in basins])
    if not np.isfinite(obs_train).all():
        raise ProtocolError('实际训练监督必须全部连续有效')
    stats = torch.from_numpy(target_stats(obs_train))
    del obs_train
    spatial_arrays = build_inputs(assets, spatial, scaler, device, validation_end) if spatial else None
    spatial_stats = stats.median(0).values.repeat(len(spatial), 1) if spatial else None
    model = DPLModel(assets, name, device).to(device)
    model.static_encoder.knots.copy_(torch.as_tensor(scaler['ple']['knots'], device=device))
    setup = dict(acceptance['training'][model.kind])
    execution_batch = acceptance.get('execution_batch', {}).get(name)
    if execution_batch is not None:
        setup.update(execution_batch)
    if 'execution_backends' in setup:
        model.bind_execution(setup['execution_backends'])
    validation_batch = setup.get('validation_batch')
    effective, micro, segment = (setup[k] for k in ('effective_batch', 'micro_batch', 'segment_days'))
    peak = setup['peak_lr']
    optimizer = make_optimizer(model, settings | {'learning_rate': peak}, setup['fused'])
    scheduler = step_scheduler(optimizer, peak)
    path = folder / 'latest.pt'
    coverage = np.zeros((len(basins), sampler.stop - sampler.first), dtype=bool)
    window_counts = np.zeros(len(basins), dtype=np.int64)
    swad = SWAD() if cfg.USE_SWAD else None
    fixed_step = cfg.FULL_SELECTION_STEPS.get(name) if cfg.RUN_MODE == 'full' else None
    stop_at_selection = fixed_step is not None and not cfg.USE_SWAD
    target_updates = fixed_step if stop_at_selection else cfg.MAX_UPDATES
    state = dict(signature=run_signature, name=name, completed=0, history=[], best=-np.inf, ref=-np.inf,
                 stale=0, steps=0, finished=False, work=None, step_lrs=[], training_seconds=0., micro=micro,
                 monitor_best=-np.inf, monitor_best_step=None)
    if path.exists():
        state = torch.load(path, map_location='cpu', weights_only=False)
        if (state['signature'], state['name'], state['normalization'], state['setup']) != (run_signature, name, scaler, setup):
            raise ProtocolError('检查点运行、站点、模型或配置身份不符')
        sampler_id = {'seed': cfg.SEED, 'offset': state['steps'] * effective}
        if state['sampler'] != sampler_id or len(state['step_lrs']) != state['steps']:
            raise ProtocolError('检查点采样偏移或学习率轨迹与全局步不符')
        model.load_state_dict(state['weights'])
        optimizer.load_state_dict(state['optimizer'])
        scheduler.load_state_dict(state['scheduler'])
        if scheduler.last_epoch != state['steps']:
            raise ProtocolError('学习率时钟与已完成更新数不符')
        restore_rng(state['rng'])
        coverage = np.unpackbits(state['coverage'], axis=1, count=coverage.shape[1]).astype(bool)
        window_counts = state['window_counts']
        if swad is not None:
            swad.__dict__.update(state['swad'])

    def save_checkpoint():
        state.update(weights=model.state_dict(), optimizer=optimizer.state_dict(), scheduler=scheduler.state_dict(),
                     rng=checkpoint_rng(), swad=swad.__dict__ if swad is not None else None, normalization=scaler, setup=setup,
                     coverage=np.packbits(coverage, axis=1), window_counts=window_counts,
                     sampler={'seed': cfg.SEED, 'offset': state['steps'] * effective})
        publish(path, state)

    def publish_best():
        if 'best_checkpoint' in state:
            publish(folder / 'best.pt', state['best_checkpoint'])
            publish(folder / 'best_temporal.csv', state['best_time_frame'])
            if spatial:
                publish(folder / 'best_spatial.csv', state['best_space_frame'])

    if state['completed']:
        publish_best()
        publish(folder / 'history.csv', state['history'])
    publish(folder / 'normalization.json', scaler)
    print(f'INFO {name} train={len(basins)} spatial={len(spatial)} batch={effective}/{state["micro"]} '
          f'window={cfg.WARMUP_DAYS}+{cfg.SUPERVISION_DAYS} checkpoint={segment} '
          f'LR init/peak/floor={cfg.MIN_LEARNING_RATE:g}/{peak:g}/{cfg.MIN_LEARNING_RATE:g} '
          f'updates={target_updates} scheduler_budget={cfg.MAX_UPDATES} validate={cfg.VALIDATE_EVERY} '
          f'resume_step={state["steps"]}', flush=True)
    print(f'INFO {name} formal_selection={fixed_step or "validation_NSE"} swad={cfg.USE_SWAD}', flush=True)
    monitor_static = arrays[1].to(device)
    base_seconds = state['training_seconds']
    started = time.perf_counter()
    while not state['finished']:
        cycle = state['completed'] + 1
        left_step = (cycle - 1) * cfg.VALIDATE_EVERY
        right_step = min(cycle * cfg.VALIDATE_EVERY, target_updates)
        cycle_start = time.perf_counter()
        model.set_training_step(state['steps'])
        ids, starts = sampler.plan(left_step * effective, (right_step - left_step) * effective)
        work = state['work']
        if work is None:
            _, previous = parameter_summary(model, monitor_static)
            work = dict(loss_total=0., ema=None, gradient=[0.] * 15, dense=None, previous=previous, seconds=0.)
        model.train()
        total = torch.tensor(work['loss_total'], device=device, dtype=torch.float64)
        ema = None if work['ema'] is None else torch.tensor(work['ema'], device=device)
        gradient = torch.tensor(work['gradient'], device=device, dtype=torch.float64)
        dense = work['dense']
        if dense:
            dense['values'] = [value.to(device) for value in dense['values']]
        if state['steps'] == left_step:
            torch.cuda.reset_peak_memory_stats(device)
        progress = tqdm(total=target_updates, initial=state['steps'], leave=False,
                        desc=f'{name} V{cycle} | {state["steps"]}/{cfg.MAX_UPDATES}', disable=None, mininterval=4,
                        bar_format='{desc} | {n_fmt}/{total_fmt} [{elapsed}<{remaining}]{postfix}')
        display_at = cycle_start
        before_steps = state['steps']
        elapsed_checkpoint = work['seconds']
        try:
            while state['steps'] < right_step:
                begin = (state['steps'] - left_step) * effective
                group = slice(begin, begin + effective)
                used_lr = optimizer.param_groups[0]['lr']
                rng = checkpoint_rng()
                while True:
                    optimizer.zero_grad(set_to_none=True)
                    try:
                        loss, theta_gradient = training_gradients(model, arrays, stats, ids[group], starts[group],
                                                                  state['micro'], segment, settings, device)
                        break
                    except torch.OutOfMemoryError:
                        if state['micro'] == 1 or getattr(model,'execution_frozen',False):
                            raise
                        state['micro'] = max(1, state['micro'] // 2)
                    optimizer.zero_grad(set_to_none=True)
                    torch.cuda.empty_cache()
                    restore_rng(rng)
                    print(f'WARN {name} 微批降至 {state["micro"]}，重试当前更新', flush=True)
                optimizer.step()
                scheduler.step()
                state['steps'] += 1
                state['step_lrs'].append(used_lr)
                total += loss
                ema = loss if ema is None else ema.lerp(loss, .05)
                gradient += theta_gradient
                if swad is not None and not model.warm_gate and not swad.closed:
                    dense = swad.sample(dense, model, state['steps'])
                if model.warm_gate and state['steps'] == cfg.GATE_WARMUP_UPDATES:
                    model.set_training_step(state['steps'])
                    print(f'INFO {name} gate unlocked after {state["steps"]} updates', flush=True)
                now = time.perf_counter()
                if now >= display_at or state['steps'] == right_step:
                    speed = (state['steps'] - before_steps) / max(now - cycle_start, 1e-6)
                    progress.set_description_str(f'{name} V{cycle} | {state["steps"]}/{target_updates}', refresh=False)
                    progress.set_postfix_str(f'Loss {float(loss):.4f}/{float(ema):.4f}, LR {used_lr:.3g}, '
                        f'B {effective}, 站日 {effective*cfg.SUPERVISION_DAYS:,}/'
                        f'{state["steps"]*effective*cfg.SUPERVISION_DAYS:,}, '
                        f'{speed*effective*cfg.SUPERVISION_DAYS:,.0f}站日/s, '
                        f'GPU {torch.cuda.memory_allocated()/2**30:.1f}/{torch.cuda.max_memory_allocated()/2**30:.1f}GiB, '
                        f'ETA {(target_updates-state["steps"])/max(speed, 1e-6)/60:.0f}min', refresh=False)
                    display_at = now + 4
                progress.update()
                if state['steps'] % cfg.CHECKPOINT_EVERY == 0 or state['steps'] == right_step:
                    state['training_seconds'] = base_seconds + now - started
                    state['work'] = dict(loss_total=float(total), ema=float(ema), gradient=gradient.cpu().tolist(),
                        dense=dense, previous=work['previous'], seconds=elapsed_checkpoint + now - cycle_start)
                    save_checkpoint()
        finally:
            progress.close()
        temporal, time_frame = validate(model, arrays, dates, basins, stats, settings, device, 'Temporal', validation_batch)
        spatial_metrics, space_frame = (validate(model, spatial_arrays, dates, spatial, spatial_stats, settings, device, 'Spatial')
                                        if spatial else (None, None))
        selected = spatial_metrics or temporal
        if dense is not None:
            swad.update(dense, selected['loss'])
        step_count = right_step - left_step
        cycle_coverage = np.zeros_like(coverage)
        for station, start in zip(ids, starts):
            offset = start - sampler.first
            cycle_coverage[station, offset:offset + cfg.SUPERVISION_DAYS] = True
        coverage |= cycle_coverage
        this_counts = np.bincount(ids, minlength=len(basins))
        window_counts += this_counts
        grouped_starts = [[] for _ in basins]
        for station, start in zip(ids, starts):
            grouped_starts[station].append(str(dates[start]))
        publish(folder / f'sampling_{right_step:05d}.parquet', dict(
                station_id=[basin.station for basin in basins], supervised_start_dates=grouped_starts,
                window_count=this_counts, cumulative_windows=window_counts,
                cycle_unique_days=cycle_coverage.sum(1), cumulative_unique_days=coverage.sum(1)))
        physical, _ = parameter_summary(model, monitor_static, work['previous'])
        for parameter, value in zip(physical, (gradient / step_count).cpu().tolist()):
            physical[parameter]['effective_gradient'] = value
        row = dict(cycle=cycle, training_loss=float(total / step_count), temporal_NSE=temporal['NSE'],
                   temporal_KGE=temporal['KGE'], spatial_NSE=spatial_metrics['NSE'] if spatial else 'NA',
                   spatial_KGE=spatial_metrics['KGE'] if spatial else 'NA',
                   spatial_positive=spatial_metrics['positive'] if spatial else 'NA',
                   spatial_negative=spatial_metrics['negative'] if spatial else 'NA',
                   optimizer_steps=state['steps'], cycle_station_days=len(ids) * cfg.SUPERVISION_DAYS,
                   supervised_station_days=state['steps'] * effective * cfg.SUPERVISION_DAYS,
                   station_coverage=float(np.mean(this_counts > 0)), unique_station_day_coverage=float(coverage.mean()),
                   effective_gradient_days=cfg.SUPERVISION_DAYS, effective_batch=effective, micro_batch=state['micro'],
                   learning_rate=state['step_lrs'][-1], next_learning_rate=optimizer.param_groups[0]['lr'],
                   seconds=elapsed_checkpoint + time.perf_counter() - cycle_start,
                   total_seconds=base_seconds + time.perf_counter() - started,
                   checkpoint_status='warmup_latest_only' if model.warm_gate else 'latest',
                   temporal_loss=temporal['loss'], spatial_loss=spatial_metrics['loss'] if spatial else 'NA',
                   mass_balance=temporal['balance'], parameter_diagnostics=json.dumps(physical),
                   physical_gate=temporal.get('physical_gate'), gate_saturation=temporal.get('gate_saturation'),
                   swad=json.dumps(swad.status()) if swad is not None else 'Disabled', warm_gate=model.warm_gate,
                   effective_physics=sum(v['effective_gradient'] > 0 for v in physical.values() if v['status']=='active'),
                   active_physics=sum(v['status']=='active' for v in physical.values()))
        if not model.warm_gate:
            value = selected['NSE']
            if value > state['monitor_best']:
                state.update(monitor_best=value, monitor_best_step=right_step)
            if (fixed_step is not None and right_step == fixed_step
                    or fixed_step is None and value > state['best']):
                state.update(best=value, best_epoch=cycle, best_step=right_step,
                             best_temporal=temporal, best_spatial=spatial_metrics)
                best_weights = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
                state.update(best_checkpoint=dict(signature=run_signature, name=name, weights=best_weights, cycle=cycle,
                             step=right_step, normalization=scaler, setup=setup, temporal=temporal, spatial=spatial_metrics),
                             best_time_frame=time_frame, best_space_frame=space_frame)
                row['checkpoint_status'] = 'best_and_latest'
            if right_step <= cfg.MIN_EARLY_STOP_UPDATES:
                state['ref'] = state['monitor_best']
            elif value > state['ref']:
                state.update(ref=value, stale=0)
            else:
                state['stale'] += 1
        row.update(best_cycle=state.get('best_epoch'), best_step=state.get('best_step'),
                   monitor_best_NSE=state['monitor_best'], monitor_best_step=state['monitor_best_step'],
                   selected_checkpoint_NSE=state['best'], early_stopping_stale=state['stale'])
        state['history'].append(row)
        early = (not stop_at_selection and right_step > cfg.MIN_EARLY_STOP_UPDATES
                 and state['stale'] >= cfg.EARLY_STOP_VALIDATIONS)
        at_target = right_step >= target_updates
        stop_reason = ('fixed_selection_step' if stop_at_selection else 'budget') if at_target else None
        state.update(completed=cycle, finished=at_target or early, work=None,
                     stop_reason='early_stop' if early else stop_reason,
                     supervised_station_days=row['supervised_station_days'], training_seconds=row['total_seconds'])
        save_checkpoint()
        if row['checkpoint_status'] == 'best_and_latest':
            publish_best()
        publish(folder / 'history.csv', state['history'])
        publish(folder / 'learning_rate.csv', dict(optimizer_step=range(1,right_step+1), learning_rate=state['step_lrs']))
        print(cycle_message(name, row), flush=True)
        print_physics(name, physical, temporal['balance'])
        if temporal.get('physical_gate') is not None:
            weights = ' '.join(f'F{i}={weight:.4f}' for i, weight in enumerate(temporal['physical_gate'], 1))
            print(f'{name} | 物理门控 {weights} | warmup={model.warm_gate}', flush=True)
    model.set_training_step(cfg.GATE_WARMUP_UPDATES)
    best = state.get('best_checkpoint')
    if (best is None or (best['signature'], best['name'], best['step']) != (run_signature, name, state['best_step'])
            or fixed_step is not None and best['step'] != fixed_step):
        raise ProtocolError('Best权重与训练身份不一致')
    choice = 'best'
    comparison = {}
    for kind in ('best', 'swad'):
        if kind == 'swad' and (swad is None or not swad.average):
            continue
        model.load_state_dict(best['weights'])
        if kind == 'swad':
            with torch.no_grad():
                for parameter, average in zip(model.parameters(), swad.average['values'], strict=True):
                    parameter.copy_(average)
        result_path = folder / f'{kind}_final_replay.json'
        if result_path.exists():
            replay = json.loads(result_path.read_text(encoding='utf-8'))
            if (replay['signature'], replay['steps']) != (run_signature, state['steps']):
                raise ProtocolError('结束后复评记录身份不符')
            comparison[kind] = replay['metrics']
        else:
            temporal, frame = validate(model, arrays, dates, basins, stats, settings, device, f'{kind} Temporal', validation_batch)
            summary = {'temporal': temporal, 'spatial': None}
            publish(folder / f'{kind}_temporal.csv', frame)
            if spatial:
                summary['spatial'], frame = validate(model, spatial_arrays, dates, spatial, spatial_stats, settings,
                                                     device, f'{kind} Spatial')
                publish(folder / f'{kind}_spatial.csv', frame)
            if kind == 'swad':
                publish(folder / 'swad.pt', dict(signature=run_signature, name=name, weights=model.state_dict(),
                        normalization=scaler, setup=setup, interval=swad.status(), comparison=summary))
            publish(result_path, dict(signature=run_signature, steps=state['steps'], metrics=summary))
            comparison[kind] = summary
    if 'swad' in comparison:
        baseline, candidate = comparison['best'], comparison['swad']
        if (candidate['spatial'] or candidate['temporal'])['NSE'] > (baseline['spatial'] or baseline['temporal'])['NSE']:
            if candidate['temporal']['NSE'] >= baseline['temporal']['NSE'] - cfg.SWAD_TEMPORAL_TOLERANCE:
                choice = 'swad'
    if choice == 'best':
        model.load_state_dict(best['weights'])
    state['selected'], state['comparison'] = choice, comparison
    interval = (swad.status() | {'evaluation': 'Evaluated' if 'swad' in comparison else 'No valid interval'}
                if swad is not None else {'evaluation': 'Disabled'})
    publish(folder / 'selection.json', dict(signature=run_signature, selected=choice, comparison=comparison, swad=interval,
            stop_reason=state['stop_reason'], successful_updates=state['steps'], best_step=state['best_step'],
            selection_rule=f'fixed_step_{fixed_step}' if fixed_step is not None else 'validation_NSE_median',
            training_seconds=state['training_seconds'], budget=dict(max_steps=cfg.MAX_UPDATES, target_updates=target_updates,
            validation_interval=cfg.VALIDATE_EVERY, warmup_steps=cfg.WARMUP_UPDATES,
            cosine_steps=cfg.MAX_UPDATES-cfg.WARMUP_UPDATES, **setup)))
    _, parameters = parameter_summary(model, monitor_static)
    if parameters is not None:
        frame = pd.DataFrame(parameters, columns=assets.names)
        frame.insert(0, 'station_id', [b.station for b in basins])
        with atomic(folder / 'generated_parameters_fp64.parquet') as temp:
            frame.to_parquet(temp, index=False, compression='zstd', compression_level=3)
    return model.eval(), scaler, state
