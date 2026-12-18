# -*- coding: utf-8 -*-
"""
@File : interventions.py
@Time : 2026-12-04
@Desc : 两套新HydroMoE七过程干预、逐站配对及综合水文指标。
@Notice  :   使用天地窥奥（3.11）环境。写入仅限本工程的结果目录。
"""

from functools import lru_cache

import numpy as np
import pandas as pd

import config as cfg
from models import legacy, legacy_functions


METRICS = ("NSE", "KGE", "RMSE", "MAE", "PBIAS", "FHV", "FLV", "FMS",
           "zero_hit_rate", "zero_false_alarm_rate", "zero_f1", "dry_spell_error_days",
           "peak_timing_error_days", "high_flow_rmse", "low_flow_rmse")


@lru_cache(maxsize=1)
def fdc():
    return legacy_functions(cfg.KNOWLEDGE / "图表绘制/过程失真.py",
                            ("ratio", "fdc_weights", "sample_fdc", "fdc_parts", "signature_batch"),
                            ("EPS", "EPS_HIGH", "FLOW_TOL", "LOG_TOL", "MIN_DAYS"))


def longest(flags):
    edges = np.flatnonzero(np.diff(np.r_[False, flags, False])).reshape(-1, 2)
    return int(np.max(edges[:, 1]-edges[:, 0], initial=0))


def ratio(a, b):
    return a / b if b else np.nan


def flow_signatures(obs, pred):
    """复用正式 FDC 口径；返回有符号百分比，退化分母保留 NaN。"""
    q, p = np.asarray(obs, np.float64), np.asarray(pred, np.float64)
    if q.shape != p.shape or q.ndim != 1:
        raise ValueError("流量签名要求等长的一维观测和预测")
    mask = np.isfinite(q) & (q >= 0)
    if not np.isfinite(p[mask]).all() or (p[mask] < 0).any():
        raise ValueError("有效观测日期对应的预测包含非有限值或负值")
    result = dict.fromkeys(("FHV", "FLV", "FMS"), np.nan)
    fun = fdc()
    if mask.sum() >= fun["MIN_DAYS"]:
        o, s = q[mask], p[mask]
        hi, lo = fun["fdc_weights"](len(o), 0, .02), fun["fdc_weights"](len(o), .7, 1)
        od, sd = np.sort(o)[None, ::-1], np.sort(s)[None, ::-1]
        parts = [fun["fdc_parts"](x, hi, lo, fun["EPS"]) for x in (od, sd)]
        # signature_batch 是 [指标, 流域]；先选流域列，不能用 [0] 取 PBIAS 行。
        signed = fun["signature_batch"](o[None], od, s[None], sd, *parts)[:, 0]
        result.update(zip(result, map(float, signed[1:4])))
    return result


def scores(obs, pred):
    q, p = np.asarray(obs, np.float64), np.asarray(pred, np.float64)
    mask = np.isfinite(q) & (q >= 0)
    reference = legacy(cfg.KNOWLEDGE, "evaluate").score(p[None], np.where(mask, q, np.nan)[None])
    row = {k: float(v[0]) for k, v in reference.items()}
    row["valid_days"] = int(row.pop("Valid_Days"))
    row.update({m: np.nan for m in METRICS if m not in row})
    if not mask.any():
        return row
    o, s = q[mask], p[mask]
    row["MAE"] = np.mean(abs(s-o))
    if np.ptp(o) == 0:
        row["NSE"] = row["KGE"] = np.nan
    row.update(flow_signatures(q, p))
    oz, sz = o == 0, s == 0
    tp, fp, fn = np.count_nonzero(oz & sz), np.count_nonzero(~oz & sz), np.count_nonzero(oz & ~sz)
    row.update(zero_hit_rate=ratio(tp, tp+fn), zero_false_alarm_rate=ratio(fp, int((~oz).sum())),
               zero_f1=ratio(2*tp, 2*tp+fp+fn), zero_observed_fraction=float(oz.mean()),
               longest_dry_spell_days=longest(mask & (q == 0)),
               dry_spell_error_days=longest(mask & (p == 0))-longest(mask & (q == 0)))
    if np.ptp(o) > 0 and np.ptp(s) > 0:
        where = np.flatnonzero(mask)
        row["peak_timing_error_days"] = int(where[np.argmax(s)]-where[np.argmax(o)])
    low, high = np.quantile(o, (.2, .95))
    for flag, sel in (("high", o >= high), ("low", o <= low)):
        row[f"{flag}_flow_rmse"] = np.sqrt(np.mean(np.square(o[sel]-s[sel])))
        row[f"{flag}_flow_days"] = int(sel.sum())
    return row


REPLAY_KEYS = ('station_id', 'test_start', 'test_end', 'weather_start', 'warmup_days', 'initialization_protocol')


def common_replays(frames):
    if not frames or any(frame.empty for frame in frames.values()):
        return pd.DataFrame()
    common = None
    for frame in frames.values():
        keys = frame[list(REPLAY_KEYS)]
        if keys.duplicated().any():
            raise ValueError('同模型出现重复评价窗口或预热身份')
        common = keys if common is None else common.merge(keys, on=list(REPLAY_KEYS), validate='one_to_one')
    return pd.concat([frame.merge(common, on=list(REPLAY_KEYS), validate='one_to_one')
                      for frame in frames.values()], ignore_index=True)


def paired(first, second, on=("station_id",), metrics=METRICS):
    # 显式诊断指标可能也被后缀规则选中，同一指标只参与一次配对。
    keys = list(on)
    fields = list(dict.fromkeys(m for m in metrics if m in first and m in second and m not in keys))
    result = first[keys+fields].merge(second[keys+fields], on=keys, how="inner",
                                          suffixes=("_reference", "_comparison"), validate="one_to_one")
    changes = {f"delta_{name}": result[f"{name}_comparison"]-result[f"{name}_reference"] for name in fields}
    return pd.concat((result, pd.DataFrame(changes, index=result.index)), axis=1)


def process_effects(frame):
    base = frame.loc[frame.intervention.eq("dynamic")]
    rows = []
    for i in range(1, 8):
        phys = frame.loc[frame.intervention.eq(f"F{i}_physical")]
        neural = frame.loc[frame.intervention.eq(f"F{i}_neural")]
        labels = REPLAY_KEYS
        p, n, pn = (paired(a, b, labels) for a, b in ((base, phys), (base, neural), (neural, phys)))
        out = pn[list(labels)].copy()
        out["process"] = f"F{i}"
        for m in METRICS:
            if f"delta_{m}" in pn:
                for tag, values in (("physical_vs_dynamic", p), ("neural_vs_dynamic", n), ("physical_vs_neural", pn)):
                    out = out.merge(values[[*labels, f"delta_{m}"]].rename(columns={f"delta_{m}": f"{tag}_{m}"}),
                                    on=list(labels), validate="one_to_one")
        rows.append(out)
    return pd.concat(rows, ignore_index=True)


def run_interventions(models, store, windows, source, folder, representatives, dynamic, weather_store):
    from data import station_table
    from transfer import run_collection
    from train import publish

    required = ('US-dPL-HydroMoE', 'Global-dPL-HydroMoE')
    common = set(windows.index)
    for label in required:
        frame = dynamic[label]
        common &= set(frame.station_id) if not frame.empty else set()
    if not common:
        raise ValueError('两套新HydroMoE没有共同有效独立目标站')
    cohort = windows.loc[sorted(common)]
    publish(folder / 'shared_cohort.csv', cohort.reset_index())
    metadata = station_table()[['continent', 'koppen_group']]
    all_effects = []
    for label in required:
        model, scale = models[label]
        frames = [dynamic[label].loc[dynamic[label].station_id.isin(common)]]
        try:
            for i in range(7):
                for branch, weight in (('physical', 0.), ('neural', 1.)):
                    group = i * 2 + (1 if branch == 'physical' else 2)
                    print(f'INFO {label} F{i+1} {branch} group={group}/14 candidates={len(cohort)}', flush=True)
                    model.intervention = {i: weight}
                    frame = run_collection(model, store, cohort, scale, folder, source, representatives,
                                           f'F{i+1}_{branch}', save_daily=False, weather_store=weather_store)
                    frames.append(frame)
        finally:
            model.intervention = {}
        merged = pd.concat(frames, ignore_index=True)
        publish(folder / f'{label}_all_intervention_metrics.csv', merged)
        all_effects.append(process_effects(merged).assign(model=label))
    keys = [*REPLAY_KEYS, 'process']
    pair = all_effects[0].merge(all_effects[1], on=keys, suffixes=('_US', '_Global'), validate='one_to_one')
    if pair.empty:
        raise ValueError('两套新HydroMoE缺少有效过程配对')
    pair = pair.join(metadata, on='station_id')
    combined = pd.concat([frame.merge(pair[keys], on=keys, validate='one_to_one') for frame in all_effects])
    combined = combined.join(metadata, on='station_id')
    comparison = 'physical_vs_neural_NSE'
    valid = pair[f'{comparison}_US'].notna() & pair[f'{comparison}_Global'].notna()
    us = np.sign(pair[f'{comparison}_US'])
    global_sign = np.sign(pair[f'{comparison}_Global'])
    pair['opposite_preference'] = np.where(valid, (us * global_sign < 0).astype(float), np.nan)
    combined['physical_win'] = np.where(combined[comparison].notna(), (combined[comparison] > 0).astype(float), np.nan)
    combined['neural_win'] = np.where(combined[comparison].notna(), (combined[comparison] < 0).astype(float), np.nan)
    publish(folder / 'all_process_effects.csv', combined)
    publish(folder / 'preference_direction_pairs.csv', pair)
    summaries = []
    for dimension in (None, 'continent', 'koppen_group'):
        grouping = ['process'] + ([dimension] if dimension else [])
        summary = combined.groupby(['model', *grouping], dropna=False).agg(
            paired_sites=('station_id', 'size'), valid_NSE=(comparison, 'count'),
            physical_win=('physical_win', 'mean'), neural_win=('neural_win', 'mean'),
            physical_minus_neural_NSE=(comparison, 'median'),
            physical_minus_dynamic_NSE=('physical_vs_dynamic_NSE', 'median'),
            neural_minus_dynamic_NSE=('neural_vs_dynamic_NSE', 'median')).reset_index()
        direction = pair.groupby(grouping, dropna=False).opposite_preference.agg(['count', 'mean']).reset_index()
        summaries.append(summary.merge(direction, on=grouping, validate='many_to_one').assign(grouping=dimension or 'global'))
    publish(folder / 'paired_group_statistics.csv', pd.concat(summaries, ignore_index=True))
    return combined


def summarize_results(frames,folder,station_metadata=None):
    from train import publish
    valid=[f for f in frames if not f.empty]
    if not valid: raise ValueError('没有正式有效指标，禁止生成空汇总充当完成')
    data=pd.concat(valid,ignore_index=True)
    if station_metadata is not None:
        data=data.merge(station_metadata.reset_index(),on='station_id',how='left',validate='many_to_one')
    publish(folder/'all_metrics.csv',data)
    summaries=[]
    for group in ('global','continent','country','koppen_group','cv_group','aridity_group','temporal_class','initialization_protocol'):
        keys=['model']+([] if group=='global' else [group])
        if any(k not in data for k in keys): continue
        for key,rows in data.groupby(keys,dropna=False,observed=True):
            key=key if isinstance(key,tuple) else (key,)
            for metric in (*METRICS, *(c for c in data if c.startswith('theta_') or c.endswith('_evaluation_mean'))):
                if metric not in rows: continue
                values=rows[metric].dropna()
                summaries.append(dict(grouping=group,**dict(zip(keys,key)),metric=metric,stations=len(rows),
                                      valid_count=len(values),station_equal_mean=values.mean(),median=values.median()))
    publish(folder/'grouped_statistics.csv',summaries)
    return data
