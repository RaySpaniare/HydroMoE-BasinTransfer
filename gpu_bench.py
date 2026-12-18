# -*- coding: utf-8 -*-
"""真实730天窗口的数值、守恒、反传和GPU吞吐验收。"""
import copy
import os
import subprocess
import sys
import time
import numpy as np
import torch

import config as cfg
from data import ProtocolError

FORMAL_VRAM_RESERVE = 0.10
NO_CHECKPOINT_THROUGHPUT_TIE = 0.03
CONSERVATION_BLOCK_INTERVAL = 8

def sync():
    torch.cuda.synchronize()


def conservation_terms(model, forcing, pred, trace):
    """按原诊断列提取残差及错误标记，计算保持在当前设备。"""
    if model.kind=='HydroMoE':
        residual=forcing[:,:,0]-pred-trace[:,:,13]-trace[:,:,14]
        storage=trace[:,:,7:13]
    else:
        residual=trace[:,:,-1];storage=trace[:,:,:6]
    invalid = (~torch.isfinite(trace).all() | ~torch.isfinite(pred).all()
               | ~torch.isfinite(residual).all() | (storage < 0).any())
    return residual, invalid


def assert_conservation(invalid, daily, absolute):
    """用一次主机读回核验本层全部未检查的分块。"""
    invalid, daily, cumulative = torch.stack((invalid.to(daily.dtype), daily.max(), absolute.max())).tolist()
    if invalid:
        raise ProtocolError('C级：NaN、Inf或负储量')
    if daily>cfg.BALANCE_DAILY_MM or cumulative>cfg.BALANCE_CUMULATIVE_MM:
        raise ProtocolError(f'C级：FP64守恒失败 daily={daily} cumulative_absolute={cumulative}')
    return dict(daily=daily,cumulative_absolute=cumulative)


def conservation(model, forcing, pred, trace):
    if model.kind == 'LSTM':
        return dict(daily=0., cumulative_absolute=0.)
    residual, invalid = conservation_terms(model, forcing, pred, trace)
    absolute = residual.detach().abs()
    return assert_conservation(invalid, absolute.max(), absolute.sum(1))


def environment():
    import psutil
    result=dict(python=sys.executable,torch=str(torch.__version__),cuda_runtime=torch.version.cuda,
                gpu=torch.cuda.get_device_name(),compute_capability=torch.cuda.get_device_capability(),
                total_memory=torch.cuda.get_device_properties(0).total_memory,
                cpu_threads=torch.get_num_threads())
    try:
        result['nvidia_smi']=subprocess.run(['nvidia-smi','--query-gpu=driver_version,memory.total','--format=csv,noheader'],
                              capture_output=True,text=True,timeout=10).stdout.strip()
    except (OSError,subprocess.TimeoutExpired) as e: result['driver_error']=str(e)
    # 运行一次真实矩阵乘，确保实际加载cuBLAS，再查进程模块而非猜安装版本。
    torch.ones(8,8,device='cuda').mm(torch.ones(8,8,device='cuda')); sync()
    libs=sorted({m.path for m in psutil.Process().memory_maps() if 'cublas' in m.path.lower()})
    result['loaded_cublas']=libs
    if os.name=='nt':
        import ctypes
        for path in libs:
            if 'cublas64' in path.lower():
                lib=ctypes.WinDLL(path);value=ctypes.c_int()
                if lib.cublasGetProperty(0,ctypes.byref(value))==0: result['cublas_major']=value.value
                if lib.cublasGetProperty(1,ctypes.byref(value))==0: result['cublas_minor']=value.value
    return result


def state_leaves(state):
    if state is None:
        return []
    if torch.is_tensor(state):
        return [state]
    return [value for part in state for value in state_leaves(part)]


@torch.no_grad()
def compare(before, after, label, rtol=2e-5, atol=2e-7):
    error = (before - after).abs()
    stats = dict(max_absolute=float(error.max()), max_relative=float(
                 (error / torch.maximum(before.abs(), after.abs()).clamp_min(atol)).max()))
    if not torch.allclose(before, after, rtol=rtol, atol=atol):
        raise ProtocolError(f'{label} 数值验收失败 {stats}')
    return stats


def loss_acceptance(assets, obs, config):
    from models import legacy_functions
    from train import nse_star_log_bias, target_stats
    scopes = [legacy_functions(cfg.KNOWLEDGE / '代码/train.py', ('loss_fn',), ()),
              legacy_functions(cfg.HYDRO / '代码/training.py', ('loss_value',), ())]
    for scope in scopes:
        scope.update(torch=torch, cfg=assets.k)
    stats = torch.from_numpy(target_stats(obs))
    observed = torch.from_numpy(obs[:, :cfg.SUPERVISION_DAYS].copy())
    observed[0, ::17] = torch.nan
    pred = (torch.nan_to_num(observed) * .8 + .1).requires_grad_()
    want = [scopes[0]['loss_fn'](pred, observed, stats, obs.shape[1], 'NSEStarLogBias', 1.),
            scopes[1]['loss_value'](pred, observed, stats, obs.shape[1], 1., config)]
    reference = nse_star_log_bias(pred, observed, stats, config, obs.shape[1]).mean()
    ref_grad, = torch.autograd.grad(reference, pred)
    result = []
    for value in want:
        gradient, = torch.autograd.grad(value, pred)
        result.append(dict(value=compare(reference.detach(), value.detach(), '历史损失'),
                           output_gradient=compare(ref_grad, gradient, '历史损失梯度')))
    # 检查不等大小微批及缺测观测，统计量仍来自源训练期。
    whole = nse_star_log_bias(pred, observed, stats, config).mean()
    # 手算本窗有效日分母，单独排除误取历史5982天归一或低流重复缩放。
    mask = torch.isfinite(observed)
    obs = torch.where(mask, observed, 0.)
    estimate = torch.where(mask, pred, 0.)
    residual = estimate - obs
    standard = (residual / (stats[:, 0:1] + config['loss_scale_eps'])).square()
    log_error = (estimate.log1p() - obs.log1p()).square()
    low = mask & (obs <= stats[:, 1:2])
    bias = residual.sum(1) / (obs.sum(1) + config['loss_scale_eps'] * mask.sum(1)).clamp_min(config['loss_scale_eps'])
    direct = (((standard + config['loss_log_weight'] * log_error).sum(1) / mask.sum(1).clamp_min(1))
               + config['loss_low_weight'] * (low * standard).sum(1) / low.sum(1).clamp_min(1)
               + config['loss_bias_weight'] * bias.square()).mean()
    result.append(dict(window_explicit_valid_denominators=compare(whole, direct, '窗口实际有效天分母'),
                       explicit_gradient=compare(torch.autograd.grad(whole, pred, retain_graph=True)[0],
                       torch.autograd.grad(direct, pred)[0], '窗口有效天分母梯度')))
    left = nse_star_log_bias(pred[:1], observed[:1], stats[:1], config).sum()
    right = nse_star_log_bias(pred[1:], observed[1:], stats[1:], config).sum()
    accumulated = (left + right) / len(pred)
    result.append(dict(window_value=compare(whole, accumulated, '365天及微批损失'),
                       window_gradient=compare(torch.autograd.grad(whole, pred)[0],
                                               torch.autograd.grad(accumulated, pred)[0], '微批梯度')))
    return result


def verify_model(model, batch, stats, config, folder):
    from train import long_window, make_optimizer, publish, seed_all, nse_star_log_bias
    # 固定随机种子及相同分段调用，以匹配动态Dropout的抽样顺序。
    result, outputs = {}, []
    active = dict(model.named_parameters())
    for enabled in (False, True):
        seed_all(cfg.SEED)
        model.train()
        model.zero_grad(set_to_none=True)
        torch.cuda.reset_peak_memory_stats()
        sync()
        started = time.perf_counter()
        q, theta, state, initial, warm_trace, trace, warm_q = long_window(model, batch, cfg.CHECKPOINT_DAYS,
                                                                  True, use_checkpoint=enabled)
        loss = nse_star_log_bias(q, batch[-1], stats, config).mean()
        if loss.ndim != 0 or q.shape != batch[-1].shape:
            raise ProtocolError(f'{model.kind} 730天接口输出无效')
        loss.backward()
        sync()
        force = batch[2]
        warm = conservation(model, force[:, :cfg.WARMUP_DAYS], warm_q, warm_trace) if warm_trace is not None else None
        supervised = conservation(model, force[:, cfg.WARMUP_DAYS:], q, trace)
        grads = {}
        for name, parameter in active.items():
            value = parameter.grad
            if value is None or not torch.isfinite(value).all():
                raise ProtocolError(f'{model.kind} 参数梯度缺失或非有限 {name}')
            grads[name] = value.detach().clone()
        if any(not torch.isfinite(v).all() for v in state_leaves(state) + state_leaves(initial)):
            raise ProtocolError(f'{model.kind} 窗口末态非有限')
        theta_gradient = None if theta is None else theta.grad.detach().abs().sum(0).cpu().tolist()
        if theta_gradient is not None:
            for name, value in zip(model.assets.names, theta_gradient):
                if name not in model.inactive and value <= 0.:
                    raise ProtocolError(f'{model.kind} 有效物理参数无梯度 {name}')
        result[str(enabled)] = dict(seconds=time.perf_counter() - started, peak_bytes=torch.cuda.max_memory_allocated(),
                                    warmup_balance=warm, supervised_balance=supervised,
                                    theta_gradients=theta_gradient)
        outputs.append((q.detach(), loss.detach(), [v.detach() for v in state_leaves(state)], grads))
    first, second = outputs
    result.update(runoff=compare(first[0], second[0], 'checkpoint runoff'),
                  loss=compare(first[1], second[1], 'checkpoint loss'),
                  state=[compare(a, b, 'checkpoint state') for a, b in zip(first[2], second[2], strict=True)],
                  gradients={k: compare(first[3][k], second[3][k], k) for k in first[3]})
    if not any(float(value.abs().sum()) > 0 for key, value in second[3].items() if key.startswith('static_encoder.')):
        raise ProtocolError(f'{model.kind} 静态编码器有效梯度为空')
    result['finite_differences'] = slow_parameter_check(model, batch)
    before = [p.detach().clone() for p in model.parameters()]
    optimizer = make_optimizer(model, config)
    optimizer.step()
    delta = [float((old - new.detach()).abs().max()) for old, new in zip(before, model.parameters())]
    if not max(delta) > 0:
        raise ProtocolError(f'{model.kind} 实际AdamW更新为空')
    result['maximum_update'] = max(delta)
    from models import DPLModel
    reloaded = DPLModel(model.assets, model.name, batch[0].device).to(batch[0].device).eval()
    reloaded.requires_grad_(False)
    reloaded.load_state_dict(model.state_dict(), strict=True)
    model.eval()
    with torch.no_grad():
        a = long_window(model, batch, 0)[0]
        b = long_window(reloaded, batch, cfg.CHECKPOINT_DAYS, use_checkpoint=False)[0]
        result['frozen_reload'] = compare(a, b, '冻结重载及跨段状态')
    publish(folder / f'{model.kind}_numerical_acceptance.json', result)
    return result


def slow_parameter_check(model, batch):
    if model.parameter_net is None:
        return []
    model.eval()
    x, raw, forcing, cover, obs = batch
    cut = cfg.WARMUP_DAYS
    with torch.no_grad():
        embedding = model.encode_static(raw)
        theta = model.theta(embedding)
        _, _, state = model(x[:, :cut], embedding, forcing[:, :cut], cover, theta=theta)
    variable = theta.detach().requires_grad_()
    q, _, _ = model(x[:, cut:], embedding, forcing[:, cut:], cover, state, theta=variable)
    error = (q - obs).square().mean()
    gradient, = torch.autograd.grad(error, variable)
    rows = []
    requested = ('lag_gw', 'lag_int', 'k_perc', 's_max', 'k_melt_base')
    for name in requested:
        if name in model.inactive:
            continue
        j = model.assets.names.index(name)
        i = int(gradient[:, j].abs().argmax())
        step = max(abs(float(theta[i, j])) * 1e-5, 1e-8)
        objective = []
        with torch.no_grad():
            for sign in (-1, 1):
                shifted = theta.clone()
                shifted[i, j] += sign * step
                value, _, _ = model(x[:, cut:], embedding, forcing[:, cut:], cover, state, theta=shifted)
                objective.append(float((value - obs).square().mean()))
        numerical = (objective[1] - objective[0]) / (2 * step)
        analytic = float(gradient[i, j])
        absolute = abs(numerical - analytic)
        relative = absolute / max(abs(numerical), abs(analytic), 1e-8)
        rows.append(dict(parameter=name, numerical=numerical, analytic=analytic, absolute=absolute, relative=relative))
        if absolute > 1e-8 and relative > .02:
            raise ProtocolError(f'{model.kind} 代表慢参数有限差分失败 {rows[-1]}')
    return rows


def benchmark_batch(model, arrays, stats, config, sampler, folder, device):
    from train import make_optimizer, publish, seed_all, training_gradients
    ids, starts = sampler.plan(0, min(cfg.EFFECTIVE_BATCH, sampler.count))
    records = []
    initial = copy.deepcopy(model.state_dict())

    def trial(effective, micro, segment, fused, updates):
        model.load_state_dict(initial)
        seed_all(cfg.SEED)
        model.train()
        optimizer = make_optimizer(model, config, fused)
        end = min(effective, len(ids))

        def step():
            optimizer.zero_grad(set_to_none=True)
            training_gradients(model, arrays, stats, ids[:end], starts[:end], micro, segment, config, device)
            optimizer.step()

        step()
        sync()
        torch.cuda.reset_peak_memory_stats()
        started = time.perf_counter()
        for _ in range(updates):
            step()
        sync()
        elapsed = (time.perf_counter() - started) / updates
        return dict(effective_batch=effective, micro_batch=micro, segment_days=segment, fused=fused,
                    seconds=elapsed, station_days_s=end * cfg.SUPERVISION_DAYS / elapsed,
                    peak_bytes=torch.cuda.max_memory_allocated(), timed_steps=updates, status='PASS')

    def attempt(effective, micro, segment):
        try:
            row = trial(effective, micro, segment, False, 1)
        except torch.OutOfMemoryError as exc:
            row = dict(effective_batch=effective, micro_batch=micro, segment_days=segment,
                       status='OOM', error=str(exc))
        model.zero_grad(set_to_none=True)
        torch.cuda.empty_cache()
        records.append(row)
        rate = f'{row["station_days_s"]:.0f} 站日/s' if row['status'] == 'PASS' else '请查看测速记录'
        print(f'{model.kind} | 测速 {effective}/{micro} | checkpoint={segment} | {row["status"]} | {rate}',
              flush=True)
        return row

    candidates = []
    effective_options = ((cfg.EFFECTIVE_BATCH,) if cfg.RUN_MODE == 'full'
                         else (cfg.EFFECTIVE_BATCH, cfg.EFFECTIVE_BATCH_FALLBACK))
    for effective in effective_options:
        micro = effective
        while micro:
            row = attempt(effective, micro, cfg.CHECKPOINT_DAYS)
            if row['status'] == 'PASS':
                candidates.append(row)
                if micro >= 2:
                    smaller = attempt(effective, micro // 2, cfg.CHECKPOINT_DAYS)
                    if smaller['status'] == 'PASS':
                        candidates.append(smaller)
                break
            micro //= 2
        if candidates:
            break
    if not candidates:
        publish(folder / f'{model.kind}_batch_benchmark.json', records)
        raise ProtocolError(f'{model.kind} 最小micro-batch仍无法完成365天反传')
    selected = max(candidates, key=lambda row: row['station_days_s'])
    reference_config = trial(effective, selected['micro_batch'], cfg.CHECKPOINT_DAYS, False, 1)
    reference_weights = {key: value.detach().clone() for key, value in model.state_dict().items()}
    try:
        fused = trial(effective, selected['micro_batch'], selected['segment_days'], True, 1)
        fused['weight_errors'] = {key: compare(value.float(), model.state_dict()[key].float(), key)
                                  for key, value in reference_weights.items()}
        if fused['seconds'] <= reference_config['seconds']:
            selected = fused
    except (RuntimeError, ProtocolError) as exc:
        fused = dict(status='REJECTED', fused=True, error=str(exc))
    records.append(fused)
    for row in records:
        row['selected'] = row is selected
    print(f'INFO benchmark {model.kind} fused={fused["status"]} '
          f'selected_effective={selected["effective_batch"]} selected_micro={selected["micro_batch"]} '
          f'checkpoint={selected["segment_days"]}', flush=True)
    publish(folder / f'{model.kind}_batch_benchmark.json', records)
    publish(folder / f'{model.kind}_batch_benchmark.csv', records)
    return {key: selected[key] for key in ('effective_batch', 'micro_batch', 'segment_days', 'fused')}


def stability_probe(model, arrays, stats, sampler, settings, folder, device):
    from train import (long_window, make_optimizer, nse_star_log_bias, publish,
                       seed_all, training_gradients, window_inputs)
    choices = (cfg.C77_PEAK_LEARNING_RATE, cfg.C77_FALLBACK_LEARNING_RATE) if model.kind == 'C77' else (settings['learning_rate'],)
    initial = copy.deepcopy(model.state_dict())
    rows, selected = [], None
    ids, starts = sampler.plan(0, 24)
    for peak in choices:
        model.load_state_dict(initial)
        seed_all(cfg.SEED)
        model.train()
        optimizer = make_optimizer(model, settings | {'learning_rate': peak})
        losses, change = [], 0.
        try:
            for step in range(3):
                group = slice(step * 8, (step + 1) * 8)
                optimizer.zero_grad(set_to_none=True)
                loss, gradient = training_gradients(model, arrays, stats, ids[group], starts[group], 8,
                                                    cfg.CHECKPOINT_DAYS, settings, device)
                if not torch.isfinite(loss) or not torch.isfinite(gradient).all():
                    raise ArithmeticError('非有限峰值学习率探针')
                optimizer.step()
                losses.append(float(loss))
            change = max(float((value - initial[name]).abs().max())
                         for name, value in model.state_dict().items() if value.is_floating_point())
            if not np.isfinite(change) or change == 0:
                raise ArithmeticError('探针权重变化无效')
            model.eval()
            with torch.no_grad():
                batch = window_inputs(arrays, ids[:8], starts[:8], device)
                q, theta, end, warm, trace_w, trace_s, q_w = long_window(model, batch, 0, True)
                check = nse_star_log_bias(q, batch[-1], stats[ids[:8]].to(device), settings)
                if not torch.isfinite(check).all() or not all(torch.isfinite(v).all() for v in state_leaves(end) + state_leaves(warm)):
                    raise ArithmeticError('峰值更新后的径流或状态非有限')
                if theta is not None:
                    conservation(model, batch[2][:, :cfg.WARMUP_DAYS], q_w, trace_w)
                    conservation(model, batch[2][:, cfg.WARMUP_DAYS:], q, trace_s)
            rows.append(dict(peak_lr=peak, status='PASS', losses=losses, max_weight_change=change))
            selected = peak
            break
        except (ArithmeticError, RuntimeError, ProtocolError) as exc:
            rows.append(dict(peak_lr=peak, status='FAILED', reason=str(exc), losses=losses))
    publish(folder / f'{model.kind}_peak_lr_probe.json', rows)
    model.zero_grad(set_to_none=True)
    model.load_state_dict(initial)
    if selected is None:
        raise ProtocolError(f'{model.kind} 峰值学习率稳定性验收失败')
    print(f'INFO {model.kind} 峰值学习率={selected:g} | 独立探针更新3步 | 正式步数仍为0', flush=True)
    return selected


def numerical_acceptance(assets, basins, representatives, folder, device, names=None):
    from models import DPLModel
    from data import WindowSampler
    from train import build_inputs, fit_scale, model_settings, publish, seed_all, target_stats, window_inputs
    sampler = WindowSampler(basins[0].dates, len(basins))
    period = slice(sampler.first, sampler.stop)
    scale = fit_scale(assets, basins, period)
    arrays = build_inputs(assets, basins, scale, device, sampler.stop)
    raw_obs = np.stack([b.q[period] for b in basins])
    stats = torch.from_numpy(target_stats(raw_obs))
    representative_ids = {b.station for b in representatives}
    indices = np.array([i for i, b in enumerate(basins) if b.station in representative_ids])
    subset = indices[np.linspace(0, len(indices) - 1, min(6, len(indices)), dtype=int)]
    result = dict(environment=environment(), precision='FP32', training={}, models={},
                  loss=loss_acceptance(assets, raw_obs[subset], assets.hcfg),
                  acceptance_stations=[basins[i].station for i in subset])
    for name in names or cfg.MODELS:
        seed_all(cfg.SEED)
        print(f'INFO Numerical acceptance {name}', flush=True)
        model = DPLModel(assets, name, device).to(device)
        model.static_encoder.knots.copy_(torch.as_tensor(scale['ple']['knots'], device=device))
        model.set_training_step(cfg.GATE_WARMUP_UPDATES)
        batch = window_inputs(arrays, subset, np.full(len(subset), sampler.first), device)
        config = model_settings(assets, name)
        selected_stats = stats[subset].to(device)
        result['models'][model.kind] = verify_model(model, batch, selected_stats, config, folder)
        peak = stability_probe(model, arrays, stats, sampler, config, folder, device)
        result['training'][model.kind] = benchmark_batch(model, arrays, stats, config, sampler, folder, device) | {'peak_lr': peak}
        del model
        torch.cuda.empty_cache()
    publish(folder / 'numerical_acceptance.json', result)
    return result


def capacity_stations(assets):
    """一次读取已审计源站，全球和美国两个源域共用原始数据。"""
    import pandas as pd
    from data import Store, climate_from_weather
    from models import digest

    if digest(cfg.DEVELOPMENT_SPLIT) != cfg.DEVELOPMENT_SPLIT_SHA256:
        raise ProtocolError('批量搜索的合规源站名单哈希不符')
    stations = sorted(pd.read_csv(cfg.DEVELOPMENT_SPLIT, usecols=['station_id'], dtype=str).station_id)
    if not stations or len(set(stations)) != len(stations):
        raise ProtocolError('批量搜索的源站名单为空或有重复')
    store = Store(cfg.SOURCE, assets)
    first, last = cfg.COMMON_HISTORY[0], cfg.TRAIN[1]
    basins = []
    for station in stations:
        frame = store.read(station, first, last)
        climate = climate_from_weather(frame, *cfg.TRAIN)[:-1]
        basins.append(store.basin(station, first, last, climate, frame=frame))
        if len(basins) % 480 == 0 or len(basins) == len(stations):
            print(f'批量搜索 | 读取源站 {len(basins)}/{len(stations)}', flush=True)
    return basins


@torch.no_grad()
def capacity_replay(model, batch, audit=False, capture_candidates=False):
    """按正式回放分段传递状态，测速窗为真实连续730天。"""
    x, static, forcing, cover, _ = batch
    embedding = model.encode_static(static)
    theta, carry = model.theta(embedding), None
    physics = model.kind != 'LSTM'
    results = []
    absolute = torch.zeros_like(cover)
    daily = absolute.new_zeros(())
    invalid = torch.zeros((), dtype=torch.bool, device=cover.device)
    history_sum = evaluation_sum = None
    boundaries = set(range(0, x.shape[1], cfg.INFERENCE_CHUNK)) | {x.shape[1]}
    if capture_candidates:
        boundaries.add(cfg.WARMUP_DAYS)
    edges = sorted(boundaries)
    for index, (start, end) in enumerate(zip(edges[:-1], edges[1:]), 1):
        weather = forcing[:, start:end]
        q, trace, carry = model(x[:, start:end], embedding, weather, cover, carry, physics, theta,
                                capture_candidates=capture_candidates)
        if physics:
            if audit or capture_candidates:
                residual, bad = conservation_terms(model, weather, q, trace)
                invalid |= bad
                daily = torch.maximum(daily, residual.abs().max())
            else:
                residual = weather[..., 0] - q - trace[..., 13] - trace[..., 14] if model.kind == 'HydroMoE' else trace[..., -1]
            absolute += residual.abs().sum(1)
            if capture_candidates:
                contribution = trace.sum(1)
                history_sum = contribution if history_sum is None else history_sum + contribution
                if end > cfg.WARMUP_DAYS:
                    contribution = trace[:, max(0, cfg.WARMUP_DAYS - start):].sum(1)
                    evaluation_sum = contribution if evaluation_sum is None else evaluation_sum + contribution
                if index % CONSERVATION_BLOCK_INTERVAL == 0 or end in (cfg.WARMUP_DAYS, x.shape[1]):
                    assert_conservation(invalid, daily, absolute)
        if end > cfg.WARMUP_DAYS:
            results.append(q[:, max(0, cfg.WARMUP_DAYS - start):])
    prediction = torch.cat(results, 1)
    diagnostics = None if history_sum is None else torch.stack((history_sum, evaluation_sum))
    if not audit:
        return prediction, None, diagnostics
    invalid |= ~torch.isfinite(prediction).all()
    return prediction, assert_conservation(invalid, daily, absolute), diagnostics


def capacity_grid(attempt, limit):
    """从64倍增，遇到OOM后在可用与失败批量之间细化。"""
    passing, failing, size = 0, None, min(64, limit)
    while True:
        if not attempt(size):
            failing = size
            break
        passing = size
        if size == limit:
            break
        size = min(2 * size, limit)
    while failing is not None and failing - passing > max(1, failing // 16):
        size = (passing + failing) // 2
        if attempt(size):
            passing = size
        else:
            failing = size
    return passing, failing


def choose_formal_training(rows):
    """吞吐差距在 3% 以内时，选择最快的无重算候选。"""
    passing = [row for row in rows if row['status'] == 'PASS']
    if not passing:
        raise ProtocolError('正式有效 batch 下没有满足显存余量的配置')
    fastest = max(passing, key=lambda row: row['station_days_s'])
    close = [row for row in passing if row['checkpoint_days'] == 0
             and row['station_days_s'] >= (1 - NO_CHECKPOINT_THROUGHPUT_TIE) * fastest['station_days_s']]
    return max(close, key=lambda row: row['station_days_s']) if close else fastest


def search_model_capacity(models=None, max_batch=524288, max_replay_batch=None, repeats=3,
                          source_basins=None, locked_training=None):
    """用同一搜索流程验收五个正式模型的训练与冻结回放批量。"""
    import gc
    import json
    from itertools import islice
    from data import WindowSampler
    from models import Assets, DPLModel, digest, identity
    from train import (build_inputs, fit_scale, long_window, make_optimizer, model_settings, nse_star_log_bias,
                       process_lock, publish, seed_all, signature, target_stats, to_device, training_gradients, window_inputs)

    names = tuple(models or cfg.FULL_MODELS)
    formal_execution = locked_training is not None and cfg.RUN_MODE == 'full'
    if formal_execution and any(plan['effective_batch'] != cfg.EFFECTIVE_BATCH for plan in locked_training.values()):
        raise ProtocolError('正式训练有效 batch 与冻结配置不一致')
    if any(name not in cfg.FULL_MODELS for name in names) or max_batch < 1 or repeats < 1:
        raise ValueError('批量搜索模型或参数无效')
    if max_replay_batch is not None and max_replay_batch < 1:
        raise ValueError('推理批量上限无效')
    if '天地窥奥' not in sys.executable or not torch.cuda.is_available():
        raise ProtocolError('批量搜索需要项目现有的天地窥奥 CUDA 环境')
    torch.set_num_threads(cfg.CPU_WORKERS)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    device = torch.device('cuda', torch.cuda.current_device())
    software = environment()
    assets = Assets()
    provenance = dict(models=names, source=identity(cfg.SOURCE), split=identity(cfg.DEVELOPMENT_SPLIT),
                      assets=assets.files, software=software, seed=cfg.SEED, max_batch=max_batch,
                      max_replay_batch=max_replay_batch, repeats=repeats, locked_training=locked_training,
                      formal_execution=formal_execution,
                      source_stations=[b.station for b in source_basins] if source_basins is not None else None,
                      code={p.name: digest(p) for p in sorted(cfg.ROOT.glob('*.py'))},
                      warmup=cfg.WARMUP_DAYS, supervision=cfg.SUPERVISION_DAYS, chunk=cfg.INFERENCE_CHUNK, formal_checkpoint_options=(0, cfg.CHECKPOINT_DAYS),
                      vram_reserve_fraction=FORMAL_VRAM_RESERVE,
                      no_checkpoint_tie_fraction=NO_CHECKPOINT_THROUGHPUT_TIE)
    key = signature(provenance)
    output = cfg.RESULT / '批量自动搜索' / key[:16]
    report_path = output / 'batch_benchmark.json'
    print(f'批量搜索 | GPU={software["gpu"]} | {len(names)} 模型 | {output}', flush=True)

    def save(result):
        publish(report_path, result)
        if result['trials']:
            publish(output / 'batch_benchmark.csv', result['trials'])

    @torch.no_grad()
    def training_balance(model, fetch, size):
        model.eval()
        worst = dict(daily=0., cumulative_absolute=0.)
        check_batch = min(cfg.INFERENCE_BATCH, cfg.LSTM_REPLAY_BATCH)
        for left in range(0, size, check_batch):
            batch, _ = fetch(left, min(size, left + check_batch))
            q, _, _, _, warm_trace, trace, warm_q = long_window(model, batch, 0, diagnostics=True)
            cut = cfg.WARMUP_DAYS
            for forcing, pred, diagnostics in ((batch[2][:, :cut], warm_q, warm_trace),
                                                (batch[2][:, cut:], q, trace)):
                stats = conservation(model, forcing, pred, diagnostics)
                for field, value in stats.items():
                    worst[field] = max(worst[field], value)
        return worst

    def search_domain(basins, domain_names, result):
        sampler = WindowSampler(basins[0].dates, len(basins))
        period = slice(sampler.first, sampler.stop)
        scaler = fit_scale(assets, basins, period)
        arrays = build_inputs(assets, basins, scaler, device, len(basins[0].dates))
        # 搜索只使用合法源域观测；每个流域的规范化量只从训练期拟合。
        observed = np.stack([basin.q[period] for basin in basins])
        if not np.isfinite(observed).all():
            raise ProtocolError('批量搜索发现非法源域训练期观测')
        source_stats = torch.from_numpy(target_stats(observed))
        del observed
        # 正式微批始终拆分同一组有效批量，开发仍可重跑容量边界试验。
        pair_count = max(v['effective_batch'] for v in locked_training.values()) if formal_execution else max_batch
        sample_count = pair_count if formal_execution else max(2 * pair_count, len(basins))
        ids, starts = sampler.plan(0, sample_count)
        pairs = np.asarray(list(islice(dict.fromkeys(zip(ids, starts)), pair_count)))
        del ids, starts
        replay_ids, replay_starts = sampler.plan(0, len(basins))
        train_limit = len(pairs)
        replay_limit = min(len(basins), max_replay_batch or len(basins))

        def make_fetch(workload):
            sites, dates = pairs.T if workload == 'training' else (replay_ids, replay_starts)

            def fetch(left, right):
                chosen = sites[left:right]
                batch = window_inputs(arrays, chosen, dates[left:right], device)
                return batch, to_device(source_stats[chosen], device)
            return fetch

        for name in domain_names:
            kind = name.split('-')[-1]
            model_record = result['results'].setdefault(name, {})
            if model_record.get('status') == 'COMPLETE':
                continue
            print(f'{name} | 批量搜索 | {len(basins)} 源站', flush=True)
            settings = model_settings(assets, name)
            locked = locked_training[kind] if locked_training is not None else None
            if locked is not None:
                settings = settings | {'learning_rate': locked['peak_lr']}
            elif kind == 'C77':
                settings = settings | {'learning_rate': cfg.C77_PEAK_LEARNING_RATE}
            seed_all(cfg.SEED)
            model = DPLModel(assets, name, device)
            model.static_encoder.knots.copy_(torch.as_tensor(scaler['ple']['knots']))
            initial = {field: value.detach().cpu().clone() for field, value in model.state_dict().items()}
            del model

            def new_model():
                seed_all(cfg.SEED)
                instance = DPLModel(assets, name, device).to(device)
                instance.load_state_dict(initial, strict=True)
                # 采用显存压力更高的完整联合训练态，包含门控梯度。
                instance.set_training_step(cfg.GATE_WARMUP_UPDATES)
                return instance

            try:
                workloads = [('replay', None)]
                if not formal_execution:
                    workloads[:0] = [('training', cfg.CHECKPOINT_DAYS), ('training', 0)]
                if locked is not None:
                    workloads[:0] = [('formal_micro', 0), ('formal_micro', cfg.CHECKPOINT_DAYS)]
                if formal_execution and kind == 'HydroMoE':
                    workloads.append(('intervention_replay', None))
                for workload, segment in workloads:
                    group = f'{workload}:{segment}'
                    if group in model_record:
                        continue
                    fetch = make_fetch(workload)
                    limit = train_limit if workload == 'training' else replay_limit
                    intervention = workload == 'intervention_replay'
                    replay = workload in ('replay', 'intervention_replay')
                    if workload == 'replay' and (formal_execution or kind == 'LSTM'):
                        cap = {'LSTM': cfg.LSTM_REPLAY_BATCH, 'C77': cfg.C77_VALIDATION_BATCH}.get(
                            kind, cfg.VALIDATION_BATCH)
                        limit = min(limit, cap)
                    known = {row['batch']: row for row in result['trials'] if row['model'] == name
                             and row['workload'] == workload and row['checkpoint_days'] == segment}

                    def trial(size):
                        model = new_model()
                        if workload == 'formal_micro':
                            effective = locked['effective_batch']
                            if effective > train_limit:
                                raise ProtocolError('搜索窗口数小于正式有效 batch')
                            ids, offsets = pairs[:effective].T
                        else:
                            batch, stats = fetch(0, size)
                            effective = size
                        if replay:
                            model.eval()
                        else:
                            model.train()
                            optimizer = make_optimizer(model, settings, fused=locked['fused'] if locked else True)
                        times = []
                        min_free = torch.cuda.mem_get_info(device)[0] if workload == 'formal_micro' or replay else None
                        for i in range(repeats + 1):
                            sync()
                            if i == 1:
                                torch.cuda.reset_peak_memory_stats()
                            started = time.perf_counter()
                            if workload == 'formal_micro':
                                optimizer.zero_grad(set_to_none=True)
                                training_gradients(model, arrays, source_stats, ids, offsets, size, segment, settings, device)
                                optimizer.step()
                            elif workload == 'training':
                                optimizer.zero_grad(set_to_none=True)
                                prediction, theta, *_ = long_window(model, batch, segment)
                                loss = nse_star_log_bias(prediction, batch[-1], stats, settings).mean()
                                loss.backward()
                                if i == 0 and theta is not None:
                                    if (theta.dtype != torch.float64 or theta.grad is None
                                            or not torch.isfinite(theta.grad).all()):
                                        raise ProtocolError('物理参数 FP64 梯度验收失败')
                                torch.nn.utils.clip_grad_norm_(model.parameters(), settings['grad_clip'], error_if_nonfinite=True)
                                optimizer.step()
                                del theta, loss, _
                            else:
                                prediction, _, diagnostics = capacity_replay(
                                    model, batch, audit=(i == 0), capture_candidates=intervention)
                                if intervention:
                                    diagnostics = diagnostics.cpu()
                                    prediction = prediction.cpu()
                            sync()
                            if i:
                                times.append(time.perf_counter() - started)
                            if min_free is not None:
                                min_free = min(min_free, torch.cuda.mem_get_info(device)[0])
                            if workload != 'formal_micro':
                                del prediction
                        seconds = float(np.median(times))
                        status = 'HEADROOM' if min_free is not None and min_free < reserve_bytes else 'PASS'
                        return dict(status=status, min_free_bytes=min_free, seconds=seconds,
                                    mean_seconds=float(np.mean(times)), timed_steps=repeats,
                                    effective_batch=effective, samples_s=effective / seconds,
                                    station_days_s=effective * cfg.SUPERVISION_DAYS / seconds,
                                    peak_bytes=torch.cuda.max_memory_allocated(),
                                    peak_reserved_bytes=torch.cuda.max_memory_reserved())

                    def attempt(size):
                        if size in known:
                            return known[size]['status'] == 'PASS'
                        try:
                            row = trial(size)
                        except torch.cuda.OutOfMemoryError as exc:
                            row = dict(status='OOM', reason=str(exc).splitlines()[0])
                        gc.collect()
                        torch.cuda.empty_cache()
                        row.update(model=name, workload=workload, batch=size, checkpoint_days=segment)
                        result['trials'].append(row)
                        known[size] = row
                        save(result)
                        if row['status'] == 'PASS':
                            detail = (f'{row["station_days_s"]:,.0f} 站日/s' if workload == 'formal_micro'
                                      else f'{row["samples_s"]:,.1f} 样本/s')
                        else:
                            detail = row['status']
                        print(f'{name} | {workload} | batch={size:,} | checkpoint={segment} | {detail}', flush=True)
                        return row['status'] == 'PASS'

                    if workload == 'formal_micro':
                        micro, failed = locked['effective_batch'], None
                        while micro and not attempt(micro):
                            failed, micro = micro, micro // 2
                        largest = micro
                        while micro > 1:
                            smaller = micro // 2
                            if (not attempt(smaller)
                                    or known[smaller]['station_days_s'] < known[micro]['station_days_s']):
                                break
                            micro = smaller
                    elif intervention:
                        for size in cfg.CUDA_SEARCH_BATCHES:
                            if size <= limit:
                                attempt(size)
                        largest = max((size for size, row in known.items() if row['status'] == 'PASS'), default=0)
                        failed = min((size for size, row in known.items() if row['status'] != 'PASS'), default=None)
                    else:
                        largest, failed = capacity_grid(attempt, limit)
                    candidates = [row for row in known.values() if row['status'] == 'PASS']
                    if not candidates:
                        # 底层分配失败和不足预留显存都不参与正式配置选择。
                        model_record[group] = dict(status='NO_FEASIBLE', smallest_failed=failed)
                        save(result)
                        continue
                    fastest = max(candidates, key=lambda row: row['samples_s'])
                    proof = None
                    if workload == 'training' and kind != 'LSTM':
                        # 梯度验收覆盖所有候选；对最快批量的代表窗口独立检查守恒。
                        proof = training_balance(new_model(), fetch, min(fastest['batch'], cfg.VALIDATION_BATCH))
                    rejected = []
                    if replay:
                        def certify(size):
                            model = new_model().eval()
                            batch, _ = fetch(0, size)
                            candidate, checked, diagnostics = capacity_replay(
                                model, batch, audit=True, capture_candidates=intervention)
                            del batch
                            count = size if intervention else min(8, size)
                            reference_batch = 64 if intervention else count
                            for left in range(0, count, reference_batch):
                                right = min(left + reference_batch, count)
                                batch, _ = fetch(left, right)
                                reference, _, diag_reference = capacity_replay(
                                    model, batch, audit=True, capture_candidates=intervention)
                                compare(reference, candidate[left:right], f'{name} 冻结回放批量一致性')
                                if intervention:
                                    compare(diag_reference, diagnostics[:, left:right], f'{name} 干预诊断逐站一致性')
                            return checked

                        for candidate in sorted(candidates, key=lambda row: row['samples_s'], reverse=True):
                            try:
                                proof = certify(candidate['batch'])
                            except (ProtocolError, torch.cuda.OutOfMemoryError) as exc:
                                rejected.append(dict(batch=candidate['batch'], reason=str(exc).splitlines()[0]))
                            else:
                                fastest = candidate
                                break
                            torch.cuda.empty_cache()
                            print(f'{name} | 回放候选未通过，继续验收 | {rejected[-1]}', flush=True)
                        else:
                            raise ProtocolError(f'{name} 无回放候选通过同输入数值和守恒验收')
                    model_record[group] = dict(status='PASS', fastest=fastest, largest_passing=largest,
                                               smallest_oom=failed, conservation=proof, rejected=rejected)
                    save(result)
                required = ['replay:None']
                if formal_execution and kind == 'HydroMoE':
                    required.append('intervention_replay:None')
                if locked is not None:
                    formal_rows = [row for row in result['trials']
                                   if row['model'] == name and row['workload'] == 'formal_micro']
                    model_record['formal_selection'] = choose_formal_training(formal_rows)
                else:
                    required.append(f'training:{cfg.CHECKPOINT_DAYS}')
                model_record['status'] = 'COMPLETE' if all(
                    model_record.get(group, {}).get('status') == 'PASS' for group in required) else 'FAILED'
            except Exception as exc:
                model_record.update(status='FAILED', reason=f'{type(exc).__name__}: {exc}')
                print(f'{name} | 搜索失败 | {model_record["reason"]}', flush=True)
            save(result)
            torch.cuda.empty_cache()

    with process_lock(output / '.search.lock'):
        result = json.loads(report_path.read_text(encoding='utf-8')) if report_path.exists() else dict(
            signature=key, provenance=provenance, trials=[], results={},
            formal_checkpoint_options=[0, cfg.CHECKPOINT_DAYS])
        if result['signature'] != key:
            raise ProtocolError('批量搜索结果身份不匹配')
        if result.get('status') == 'COMPLETE':
            print(f'批量搜索 | 复用匹配的已完成结果 | {report_path}', flush=True)
            return output
        torch.cuda.empty_cache()
        free, total = torch.cuda.mem_get_info(device)
        previous_fraction = torch.cuda.get_per_process_memory_fraction(device)
        reserve_bytes = round(total * FORMAL_VRAM_RESERVE)
        # mem_get_info 的已用部分包含本进程已有的 PyTorch 预留块。
        reserved = torch.cuda.memory_reserved(device)
        budget = min(previous_fraction, (free + reserved - reserve_bytes) / total)
        if budget <= 0.:
            raise ProtocolError('批量搜索的可用专用显存不足')
        torch.cuda.set_per_process_memory_fraction(budget, device)
        try:
            result.update(status='RUNNING', allocator_limit_bytes=int(total * budget), vram_reserve_bytes=reserve_bytes)
            save(result)
            basins = source_basins if source_basins is not None else capacity_stations(assets)
            for us in (False, True):
                domain_names = tuple(name for name in names if name.startswith('US-') == us
                                     and result['results'].get(name, {}).get('status') != 'COMPLETE')
                if not domain_names:
                    continue
                domain = [b for b in basins if b.station in assets.cohort] if us else basins
                if us and len(domain) != cfg.US_COUNT:
                    raise ProtocolError('美国源域名单与正式锁定数量不符')
                search_domain(domain, domain_names, result)
                gc.collect()
                torch.cuda.empty_cache()
            result['status'] = 'COMPLETE' if all(result['results'].get(name, {}).get('status') == 'COMPLETE'
                                                 for name in names) else 'FAILED'
        except BaseException as exc:
            result.update(status='INTERRUPTED' if isinstance(exc, KeyboardInterrupt) else 'FAILED',
                          reason=f'{type(exc).__name__}: {exc}')
            raise
        finally:
            torch.cuda.set_per_process_memory_fraction(previous_fraction, device)
            save(result)
        print(f'批量搜索 | {result["status"]} | {report_path}', flush=True)
        if result['status'] != 'COMPLETE':
            raise ProtocolError(f'部分模型的批量搜索未通过，详见 {report_path}')
    return output
