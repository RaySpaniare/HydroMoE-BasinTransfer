# -*- coding: utf-8 -*-
"""一键运行源域空间开发，或在配置切换后进入全量训练和冻结迁移。"""
import argparse
import os
from contextlib import redirect_stdout, redirect_stderr
import json
import sys
import time
import traceback
import numpy as np
import pandas as pd
import torch
from tqdm import tqdm
import config as cfg
from data import (ProtocolError,Store,load_source,audit_independence,representatives,
                  development_split,quality_function,days)
from models import Assets,LegacyModel,digest,identity
from train import atomic,publish,signature,process_lock,fit
from gpu_bench import numerical_acceptance, search_model_capacity
from transfer import (warmup_acceptance,historical_replay,run_collection,china_windows)
from interventions import REPLAY_KEYS,run_interventions,summarize_results,paired,common_replays


class Tee:
    """仅在终端刷新进度。日志保留摘要、警告和异常。"""
    def __init__(self, stream, log):
        self.stream, self.log = stream, log

    def write(self, text):
        self.stream.write(text)
        if '\r' not in text:
            self.log.write(text)
        return len(text)

    def isatty(self):
        return self.stream.isatty()

    def flush(self):
        self.stream.flush()
        self.log.flush()


def method_identity(code=None):
    configuration = {key: str(value) if hasattr(value, 'resolve') else value
                     for key, value in cfg.settings().items()
                     if key not in {'RUN_MODE', 'MODELS', 'APPROVED_DEVELOPMENT', 'APPROVED_LOCK_SHA256',
                                    'ENGINE_ROOT', 'RESULT', 'FULL_SELECTION_STEPS'}}
    if code is None:
        code = {p.name: digest(p) for p in cfg.ROOT.glob('*.py')}
    return signature(dict(configuration=configuration, code={k: v for k, v in code.items() if k != 'config.py'},
                          source=identity(cfg.SOURCE), spatial=identity(cfg.SPATIAL),
                          station_metadata=identity(cfg.STATIONS), development_split=identity(cfg.DEVELOPMENT_SPLIT)))


def checked_backend(assets):
    """为当前检出目录加载已验收的加速后端执行计划。"""
    sys.path.insert(0, str(cfg.ENGINE_ROOT))
    import engine

    model_root = getattr(engine, "MODEL_ROOT", None)
    if model_root is None:
        model_root = engine.config.MODEL
    if model_root.resolve() != cfg.ROOT:
        raise ProtocolError('The selected engine acceptance must refer to this checkout.')
    return engine.load_production_plan(assets)


class Execution:
    def __init__(self):
        if not torch.cuda.is_available():
            raise RuntimeError('The training pipeline requires a CUDA-enabled PyTorch runtime.')
        sys.stdout.reconfigure(encoding='utf-8',errors='replace')
        sys.stderr.reconfigure(encoding='utf-8',errors='replace')
        torch.set_num_threads(cfg.CPU_WORKERS)
        torch.backends.cuda.matmul.allow_tf32=False
        torch.backends.cudnn.allow_tf32=False
        if (cfg.RUN_MODE == 'development' and cfg.MODELS != cfg.FULL_MODELS[:2]
                or cfg.RUN_MODE == 'full' and cfg.MODELS != cfg.FULL_MODELS
                or cfg.RUN_MODE not in {'development', 'full'} or cfg.USE_CMA_TEACHER):
            raise ProtocolError('运行模式、模型列表或教师配置与锁定协议不符')
        self.assets = Assets(cfg.HYDROMOE_GATE_MODE)
        if (self.assets.train, self.assets.val, self.assets.test) != (cfg.TRAIN, cfg.VALIDATION, cfg.PRIMARY):
            raise ProtocolError('历史资产的时间协议不符')
        nc = self.assets.hcfg
        weights = (nc['loss_scale_eps'], nc['loss_log_weight'], nc['loss_low_weight'], nc['loss_bias_weight'])
        if weights != (self.assets.k.SCALE_EPS, self.assets.k.LOG_LOSS_WEIGHT,
                                                   self.assets.k.LOW_FLOW_WEIGHT, self.assets.k.BIAS_LOSS_WEIGHT):
            raise ProtocolError('历史正式损失常数与统一实现不一致')
        self.actual_code = {p.name: digest(p) for p in cfg.ROOT.glob('*.py')}
        self.method = method_identity(self.actual_code)
        self.backend_plan = None
        if cfg.RUN_MODE == 'full':
            self.backend_plan = checked_backend(self.assets)
        input_paths = (cfg.SOURCE, cfg.SPATIAL, cfg.STATIONS, cfg.TARGET_WINDOWS, cfg.DATA_MANIFEST,
                       cfg.TARGET_MANIFEST, cfg.QUALITY_CSV, cfg.US, cfg.DEVELOPMENT_SPLIT)
        if cfg.RUN_MODE == 'full':
            input_paths += (cfg.TARGET, cfg.GLOBAL, cfg.CHINA, cfg.CHINA_AUDIT,
                            cfg.APPROVED_DEVELOPMENT / 'development_lock.json')
        self.provenance = dict(protocol=cfg.PROTOCOL, run_mode=cfg.RUN_MODE, models=cfg.MODELS,
            method=self.method, gate_mode=self.assets.hydro_gate_mode, code=self.actual_code,
            inputs={str(p):identity(p) for p in input_paths}, assets=self.assets.files, python=sys.executable,
            torch=str(torch.__version__), seed=cfg.SEED, cuda_runtime=torch.version.cuda,
            gpu=torch.cuda.get_device_name(), gpu_capability=torch.cuda.get_device_capability(),
            backend_selection=self.backend_plan,
            execution_policy=dict(fixed_selection_stop=not cfg.USE_SWAD, scheduler_steps=cfg.MAX_UPDATES,
                                  formal_selection_steps=cfg.FULL_SELECTION_STEPS, training_batch=cfg.EFFECTIVE_BATCH,
                                  validation_caps={'LSTM': cfg.LSTM_REPLAY_BATCH, 'C77': cfg.C77_VALIDATION_BATCH,
                                                   'other': cfg.VALIDATION_BATCH},
                                  migration_file_cap=cfg.INFERENCE_BATCH, hydro_intervention_search=True))
        self.key = signature(self.provenance)
        self.root=cfg.RESULT/self.key[:16]
        self.folders=[self.root/d for d in cfg.FOLDERS]
        for directory in self.folders[:2]:
            directory.mkdir(parents=True, exist_ok=True)
        self.status_path=self.root/'execution_state.json'
        self.status=json.loads(self.status_path.read_text(encoding='utf-8')) if self.status_path.exists() else {}
        self.device=torch.device('cuda')
        self.models={};self.dynamic={};self.source_scores={};self.started=time.perf_counter()
        self.source=[];self.actual_source_count=None

    def mark(self,label,status,**details):
        self.status[label]=dict(status=status,updated_local=time.strftime('%Y-%m-%d %H:%M:%S'),**details)
        publish(self.status_path,self.status)
        self.report()
        print(f'INFO stage={label} status={status}',flush=True)

    def report(self):
        development = cfg.RUN_MODE == 'development'
        title = '全球模型训练优化报告' if development else '全球可微水文模型训练与迁移审计报告'
        lines = [f'# {title}', '', f'运行签名为 `{self.key}`。模式为 `{cfg.RUN_MODE}`。',
                 f'源域实际合规站数为 {self.actual_source_count}。', '',
                 f'历史气象自 {cfg.COMMON_HISTORY[0]} 起，源训练 {cfg.TRAIN[0]} 至 {cfg.TRAIN[1]}，'
                 f'验证 {cfg.VALIDATION[0]} 至 {cfg.VALIDATION[1]}，正式时间测试 {cfg.PRIMARY[0]} 至 {cfg.PRIMARY[1]}。', '',
                 '|阶段|状态|详情|', '|---|---|---|']
        for label, row in self.status.items():
            details = '、'.join(f'{k}={v}' for k, v in row.items() if k not in ('status', 'updated_local'))
            lines.append(f'|{label}|{row["status"]}|{details}|')
        lines.extend(['', '## 训练与评价协议', '',
            '- 365天在线无梯度气象预热和365天连续监督，各窗口只采样一次静态扰动。PLE-8投影至32维。',
            '- NSEStarLogBias保留历史训练流量尺度和低流阈值。低流及有效观测分母按当前窗口计数，Bias是365天窗口估计。',
            f'- 每{cfg.VALIDATE_EVERY}步验证，最多{cfg.MAX_UPDATES}步。{cfg.WARMUP_UPDATES}步线性暖机后余弦退火。'
            f'第{cfg.MIN_EARLY_STOP_UPDATES}步评分后开始累计早停耐心，连续{cfg.EARLY_STOP_VALIDATIONS}次验证无改善方可停止。',
            ('- SWAD每个成功更新取样，按360步验证损失界定平均区间。训练结束后重新回放Best与有效SWAD。'
             if cfg.USE_SWAD else '- 正式选用Best。C77和LSTM使用外部配置锁定的选择步；C70与两套HydroMoE由源域时间NSE选模。'),
            f'- 两套HydroMoE共用门控暖机规则，先固定物理／神经权重各0.5，完成{cfg.GATE_WARMUP_UPDATES}次更新后解冻。',
            '- 本轮从独立初始化开始，历史开发权重仅作已保存指标对照。',
            '- C77关闭静态噪声和Dropout；LSTM沿用外部配置。C77峰值学习率由独立稳定性探针确认。',
            '- 源域当前空间开发和历史全源训练的正式测试使用不同队列和协议。旧正式目标结果属于已观察外部基准。',
            '- 训练期仅使用合法源域的监督。正式目标不参与选择。两套HydroMoE使用同一训练规则和独立权重。',
            '- 外部配置指定的训练期零流比例豁免站点及原因写入源域审计。',
            '- 验证批量回放与原逐站指标向量化共用相同冻结权重、完整日期和状态。显存不足时降低验证批量。',
            '- 历史资产按原尺度、模型结构和正式身份处理。G1门控的物理权重为1减原神经权重。',
            '- 机制干预评价模型分支兼容性。正式结果记录实际连续预热范围及C级异常，并按共同日期与站点配对。'])
        if development:
            audit = self.status.get('01_数据及空间身份', {})
            reason = audit.get('excluded_reasons', {})
            if reason:
                lines += ['', '## 源站排除原因', ''] + [f'- {key} {count}站' for key, count in reason.items()]
            compare_path = self.root / '与上一开发运行对照.csv'
            if compare_path.exists():
                comparisons = pd.read_csv(compare_path)
                overall = comparisons.loc[comparisons.koppen_group.eq('全部')]
                lines += ['', '## 固定开发集配对对照', '',
                          '|模型|验证|站数|旧NSE|新NSE|配对NSE变化中位数|旧KGE|新KGE|',
                          '|---|---|---:|---:|---:|---:|---:|---:|']
                for row in overall.itertuples(index=False):
                    lines.append(f'|{row.model}|{row.validation}|{row.paired_sites}|{row.old_NSE:.4f}|'
                                 f'{row.new_NSE:.4f}|{row.paired_delta_NSE:.4f}|{row.old_KGE:.4f}|{row.new_KGE:.4f}|')
                lines += ['', '完整气候组与逐站配对见同目录CSV。']
                falls = overall.loc[(overall.validation == 'spatial') & (overall.new_NSE <= overall.old_NSE)]
                if not falls.empty:
                    lines += ['未改善模型保留上一开发运行的最佳权重。先结合本轮学习率、站日覆盖与气候组配对变化检查瓶颈，随后再判断是否需单变量对照。']
        else:
            lines += ['', '## 正式结果与可比范围', '',
                      f'固定种子 {cfg.SEED}。比较键包括站点、评价开始及结束日期和气象预热身份。',
                      '双时间窗口仅在两个窗口均有效且使用相同气象预热起点的站点上配对。',
                      '中国辅助结果独立存放。来源未确认的数据保留其验收状态。',
                      '两套HydroMoE各执行7个过程、每过程分别强制物理和神经，共14组干预。过程偏好依据配对结果。']
            summaries = [('源域时间测试', self.folders[11] / '源域时间共同队列'),
                         ('全球正式迁移', self.folders[11] / '正式五模型'),
                         ('新旧共同队列', self.folders[11] / '新旧共同队列'),
                         ('中国正式共同队列', self.folders[10] / '正式独立验证' / '共同队列'),
                         ('中国辅助共同队列', self.folders[10] / '辅助验证_来源未确认' / '共同队列')]
            for label, folder in summaries:
                path = folder / 'grouped_statistics.csv'
                if path.exists():
                    table = pd.read_csv(path)
                    rows = table.loc[table.grouping.eq('global') & table.metric.isin(['NSE','KGE'])]
                    if not rows.empty:
                        lines += ['', f'### {label}', '', '|模型|共同站数|NSE中位数|KGE中位数|',
                                  '|---|---:|---:|---:|']
                        for model, group in rows.groupby('model'):
                            metric = group.set_index('metric')['median']
                            lines.append(f'|{model}|{int(group.stations.iloc[0])}|'
                                         f'{metric.get("NSE",float("nan")):.4f}|{metric.get("KGE",float("nan")):.4f}|')
            for label, path in [('历史共同队列配对', self.folders[11]/'历史共同队列汇总.csv'),
                                ('过程反事实配对', self.folders[8]/'paired_group_statistics.csv'),
                                ('双时间窗口配对', self.folders[9]/'paired_window_medians.csv')]:
                if path.exists():
                    lines.append(f'- [{label}]({path.relative_to(self.root).as_posix()})')
        with atomic(self.root / f'{title}.md') as temp:
            temp.write_text('\n'.join(lines) + '\n', encoding='utf-8')

    def audit(self):
        self.mark('01_数据及空间身份', 'RUNNING')
        expected = json.loads(cfg.TARGET_MANIFEST.read_text(encoding='utf-8-sig'))
        checks = [(cfg.SOURCE, 'training_sha256'), (cfg.SPATIAL, 'spatial_sha256')]
        if cfg.RUN_MODE == 'full':
            checks += [(cfg.TARGET, 'sha256'), (cfg.GLOBAL, 'mother_sha256')]
        for path, key in checks:
            print(f'INFO verifying input SHA256 {path.name}', flush=True)
            if digest(path) != expected[key]:
                raise ProtocolError(f'输入数据发布SHA256不符 {path}')
        store, basins, failed = load_source(self.assets, self.folders[0])
        excluded = set(failed.station_id)
        publish(self.folders[0] / 'excluded_source_raw_recheck.csv', failed)
        self.source = [b for b in basins if b.station not in excluded]
        self.actual_source_count = len(self.source)
        self.assets.legacy_static_by_id = {b.station: b.static for b in basins if b.station in self.assets.cohort}
        self.us = [b for b in self.source if b.station in self.assets.cohort]
        self.source_store = store
        self.spatial = pd.read_csv(cfg.SPATIAL, dtype={'station_id': str}).set_index('station_id', verify_integrity=True)
        self.dev_train, self.dev_spatial, self.split = self.source, [], None
        if cfg.RUN_MODE == 'full':
            if digest(cfg.DEVELOPMENT_SPLIT) != cfg.DEVELOPMENT_SPLIT_SHA256:
                raise ProtocolError('固定开发划分的哈希不符')
            approved = pd.read_csv(cfg.DEVELOPMENT_SPLIT, usecols=['station_id'], dtype=str)
            if ((len(self.source), len(self.us)) != (cfg.FULL_SOURCE_COUNT, cfg.US_COUNT)
                    or set(approved.station_id) != {b.station for b in self.source}):
                raise ProtocolError(f'正式源队列与批准名单不符 global={len(self.source)} US={len(self.us)}')
        if cfg.RUN_MODE == 'development':
            self.dev_train, self.dev_spatial, self.split = development_split(self.source, self.spatial, self.folders[0])
        else:
            self.target, self.windows, self.spatial, missing = audit_independence(self.assets, store, self.folders[0])
            self.mother = Store(cfg.GLOBAL, self.assets)
            if missing:
                raise ProtocolError(f'正式源站空间关系未覆盖 {missing}')
            chosen = []
            for _, group in self.windows.groupby('window_type'):
                order = group.sort_values('runoff_cv').index
                chosen.extend(order[np.linspace(0, len(order) - 1, min(5, len(order)), dtype=int)].tolist())
            self.target_representatives = sorted(set(chosen))[:cfg.REPRESENTATIVE_COUNT]
            publish(self.folders[0] / 'target_trace_representatives.json', self.target_representatives)
        self.representatives = representatives(self.dev_train)
        publish(self.folders[0] / 'source_data_audit.json',
                dict(source=store.audit(), original_us_ids=self.assets.cohort, us_source_file=str(cfg.SOURCE),
                     historical_us_source_file=identity(cfg.US), eligible_us_ids=[b.station for b in self.us],
                     authorized_zero_fraction_exemptions=list(cfg.SOURCE_ZERO_FRACTION_EXEMPTIONS),
                     legacy_assets_errors=self.assets.errors, excluded=sorted(excluded),
                     candidate_global=len(store.index), global_eligible=len(self.source),
                     development_station_count=len(self.dev_spatial)))
        (self.folders[0] / '水文状态信息.txt').write_text(
             '逐站校验升序、无缺日、无重复，训练与验证的日期相接。训练监督365天，前置真实气象365天。\n'
             '验证从1986-05-16连续回放，状态跨评价边界保持连续，只评分配置日期。\n'
             '仅源训练站拟合输入尺度及PLE。正式目标径流只用于预定五年评价。\n', encoding='utf-8')
        failure_causes = failed.exclusion_reason.copy()
        for index, row in failed.iterrows():
            if row.exclusion_reason == 'strict_source_training_runoff_qc':
                flags = []
                if row.exclude_zero_fraction:
                    flags.append('零流比例超过20%')
                if row.exclude_long_low:
                    flags.append('连续低流超过180天')
                failure_causes.at[index] = '且'.join(flags)
        self.mark('01_数据及空间身份', 'DONE', eligible=len(self.source), excluded=len(excluded),
                  excluded_reasons=failure_causes.value_counts().to_dict(),
                  US=len(self.us), development_training=len(self.dev_train), spatial_development=len(self.dev_spatial))

    def approved_development(self):
        path = cfg.APPROVED_DEVELOPMENT / 'development_lock.json'
        if digest(path) != cfg.APPROVED_LOCK_SHA256:
            raise ProtocolError('正式训练依赖的开发锁定记录校验失败')
        lock = json.loads(path.read_text(encoding='utf-8'))
        identity_path = path.with_name('run_identity.json')
        prior = json.loads(identity_path.read_text(encoding='utf-8'))
        key = prior.pop('signature')
        status = json.loads(path.with_name('execution_state.json').read_text(encoding='utf-8'))
        if (signature(prior) != key or key != lock['signature'] or not key.startswith(cfg.APPROVED_DEVELOPMENT.name)
                or lock['method'] != prior['method'] or lock['method'] != self.method
                or status['overall']['status'] != 'COMPLETE'
                or prior['run_mode'] != 'development' or prior['seed'] != cfg.SEED
                or tuple(lock['models']) != cfg.FULL_MODELS[:2]
                or lock['max_updates'] != cfg.MAX_UPDATES or lock['validation_interval'] != cfg.VALIDATE_EVERY):
            raise ProtocolError('开发运行、训练预算或配置身份不符')
        paths = (cfg.SOURCE, cfg.SPATIAL, cfg.STATIONS, cfg.DEVELOPMENT_SPLIT)
        if any(prior['inputs'].get(str(path)) != identity(path) for path in paths):
            raise ProtocolError('正式源数据与锁定开发运行不符')
        for name, step in cfg.FULL_SELECTION_STEPS.items():
            selection = json.loads((path.parent / name / 'selection.json').read_text(encoding='utf-8'))
            budget = selection['budget']
            peak = cfg.C77_PEAK_LEARNING_RATE if name.endswith('C77') else self.assets.kcfg['learning_rate']
            if (selection['signature'] != key or selection['selected'] != 'best' or selection['best_step'] != step
                    or budget['max_steps'] != cfg.MAX_UPDATES or budget['warmup_steps'] != cfg.WARMUP_UPDATES
                    or budget['cosine_steps'] != cfg.MAX_UPDATES - cfg.WARMUP_UPDATES
                    or budget['peak_lr'] != peak
                    or lock['acceptance']['training'][name.split('-')[-1]] !=
                    {k: budget[k] for k in ('effective_batch', 'micro_batch', 'segment_days', 'fused', 'peak_lr')}):
                raise ProtocolError(f'{name} 开发选模时点或训练配置不符')
        return lock

    def preflight(self):
        """只校验本次协议身份，各模型的工程验收随该模型执行。"""
        path = self.folders[1] / 'numerical_acceptance.json'
        stage = '02_训练协议身份'
        self.mark(stage, 'RUNNING')
        lock = self.approved_development() if cfg.RUN_MODE == 'full' else None
        development_signature = lock['signature'] if lock else None
        if path.exists():
            self.acceptance = json.loads(path.read_text(encoding='utf-8'))
            if (self.acceptance.get('signature'), self.acceptance.get('development_signature')) != (
                    self.key, development_signature):
                raise ProtocolError('工程验收记录身份不符')
        else:
            self.acceptance = dict(lock['acceptance']) if lock else dict(training={}, models={})
            self.acceptance.update(signature=self.key, development_signature=development_signature,
                                   execution_batch={})
            publish(path, self.acceptance)
        self.mark(stage, 'DONE', physics='FP64', neural='FP32')

    def prepare_model(self, name, source, index):
        """单模型验收和批量搜索完成后，锁定该模型的执行批量。"""
        stage = '02_批量搜索_' + name
        plans = self.acceptance['execution_batch']
        if name in plans:
            self.mark(stage, 'DONE', cached=True, **plans[name])
            return

        path = self.folders[1] / 'numerical_acceptance.json'
        if self.backend_plan is not None:
            model_plan = self.backend_plan['models'][name]
            training = model_plan['training']
            self.acceptance['training'][name.split('-')[-1]] = training['optimizer']
            plans[name] = dict(training['optimizer'], effective_batch=training['batch'],
                               micro_batch=training['micro_batch'], segment_days=training['segment_days'],
                               validation_batch=model_plan['validation']['batch'],
                               migration_batch=model_plan['migration']['batch'],
                               intervention_batch=model_plan.get('intervention',model_plan['migration'])['batch'],
                               execution_backends=model_plan, selection_sha256=self.backend_plan['file_sha256'])
            publish(path,self.acceptance)
            self.mark(stage,'DONE',frozen=True,**plans[name])
            return
        self.mark(stage, 'RUNNING', model_number=index, models=len(cfg.MODELS), source_stations=len(source))
        print(f'INFO 批量搜索 {index}/{len(cfg.MODELS)} {name}', flush=True)
        try:
            kind = name.split('-')[-1]
            locked = self.acceptance['training']
            if kind not in locked:
                extra = numerical_acceptance(self.assets, source, representatives(source),
                                             self.folders[1] / name, self.device, (name,))
                locked.update(extra['training'])
                self.acceptance['models'].update(extra['models'])
                publish(path, self.acceptance)
            base = locked[kind]
            folder = search_model_capacity(models=(name,), source_basins=source, locked_training={kind: base})
            report = json.loads((folder / 'batch_benchmark.json').read_text(encoding='utf-8'))
            result = report['results'][name]
            formal = result['formal_selection']
            micro, segment = formal['batch'], formal['checkpoint_days']
            replay = result['replay:None']['fastest']['batch']
            validation_cap = {'C77': cfg.C77_VALIDATION_BATCH, 'LSTM': cfg.LSTM_REPLAY_BATCH}.get(
                kind, cfg.VALIDATION_BATCH)
            # 常规迁移限制站点文件句柄，单独采用干预诊断回放的实测批量。
            intervention = result.get('intervention_replay:None', {}).get('fastest', {}).get('batch', replay)
            peak = max(row['batch'] for row in report['trials'] if row['model'] == name
                       and row['workload'] in ('formal_micro', 'training'))
            plans[name] = dict(effective_batch=base['effective_batch'], micro_batch=micro, segment_days=segment,
                               validation_batch=min(replay, validation_cap), migration_batch=min(replay, cfg.INFERENCE_BATCH),
                               intervention_batch=intervention, largest_tested_batch=peak,
                               station_days_s=formal['station_days_s'], search_signature=report['signature'])
            publish(path, self.acceptance)
            print(f'INFO {name} 最大测试batch={peak} | 正式batch={base["effective_batch"]}/{micro} '
                  f'checkpoint={segment} | {formal["station_days_s"]:,.0f} 站日/s '
                  f'| validation={plans[name]["validation_batch"]} | migration={plans[name]["migration_batch"]} '
                  f'| intervention={intervention}',
                  flush=True)
            self.mark(stage, 'DONE', cached=False, **plans[name])
        except Exception as exc:
            self.mark(stage, 'FAILED', reason=str(exc))
            raise

    def train_models(self):
        for index, name in enumerate(cfg.MODELS, 1):
            stage = '03_源域训练_' + name
            source = self.us if name.startswith('US-') else self.dev_train
            folder = self.root / name
            try:
                self.prepare_model(name, source, index)
                self.mark(stage, 'RUNNING', model_number=index, models=len(cfg.MODELS))
                print(f'INFO 正式训练 {index}/{len(cfg.MODELS)} {name}', flush=True)
                model, scaler, state = fit(self.assets, name, source, self.dev_spatial,
                                          folder, self.acceptance, self.device, self.key)
                model.requires_grad_(False)
                chosen = self.acceptance.get('execution_batch', {}).get(name)
                if chosen is not None:
                    model.validation_batch = chosen['validation_batch']
                    model.migration_batch = chosen['migration_batch']
                    model.intervention_batch = chosen['intervention_batch']
                    model.execution_identity = chosen.get('selection_sha256')
                model.weight_identity = digest(folder / f'{state["selected"]}.pt')
                self.models[name] = (model, scaler)
                comparisons = state['comparison']
                if self.split is not None:
                    for side in ('temporal', 'spatial'):
                        for kind in comparisons:
                            frame = pd.read_csv(folder / f'{kind}_{side}.csv', dtype={'station_id': str})
                            groups = frame.join(self.split[['koppen_group']], on='station_id').groupby(
                                'koppen_group', dropna=False).agg(stations=('station_id', 'size'),
                                                                  NSE=('NSE', 'median'), KGE=('KGE', 'median'))
                            publish(folder / f'{kind}_{side}_climates.csv', groups.reset_index())
                    if 'swad' in comparisons:
                        keys = ('temporal', 'spatial')
                        for side in keys:
                            best = pd.read_csv(folder / f'best_{side}.csv', dtype={'station_id': str})
                            swad = pd.read_csv(folder / f'swad_{side}.csv', dtype={'station_id': str})
                            publish(folder / f'swad_vs_best_{side}.csv', paired(best, swad))
                self.mark(stage, 'DONE', training_sites=len(source), validation_cycles=state['completed'],
                          best_step=state['best_step'], steps=state['steps'], stop_reason=state['stop_reason'],
                          supervised_days=state['supervised_station_days'], training_seconds=state['training_seconds'],
                          selected=state['selected'],
                          best_temporal=state['best_temporal']['NSE'], best_spatial=(
                          state['best_spatial']['NSE'] if state['best_spatial'] else 'NA'),
                          swad_spatial=comparisons.get('swad', {}).get('spatial', {}).get('NSE', 'NA')
                          if self.dev_spatial else 'NA')
            except Exception as exc:
                self.mark(stage, 'FAILED', reason=str(exc))
                traceback.print_exc()
        if len(self.models) != len(cfg.MODELS):
            raise ProtocolError('存在未完成的模型训练')
        self.mark('04_冻结选定权重', 'DONE', models=list(self.models))

    def compare_development(self):
        rows = []
        prior_root = cfg.HISTORICAL_DEVELOPMENT
        for name in cfg.MODELS:
            history = json.loads((prior_root / name / 'selection.json').read_text(encoding='utf-8'))
            current = json.loads((self.root / name / 'selection.json').read_text(encoding='utf-8'))
            for side in ('temporal', 'spatial'):
                old = pd.read_csv(prior_root / name / f'{history["selected"]}_{side}.csv', dtype={'station_id': str})
                new = pd.read_csv(self.root / name / f'{current["selected"]}_{side}.csv', dtype={'station_id': str})
                frame = paired(old, new).join(self.split[['koppen_group']], on='station_id')
                if len(frame) != len(old) or len(frame) != len(new):
                    raise ProtocolError(f'{name} {side} 历史开发配对站点身份不符')
                publish(self.root / name / f'vs_historical_development_{side}.csv', frame)
                for climate, group in [('全部', frame), *frame.groupby('koppen_group', dropna=False)]:
                    item = dict(model=name, validation=side, koppen_group=climate, paired_sites=len(group),
                                old_weight=history['selected'], new_weight=current['selected'])
                    for metric in ('NSE', 'KGE'):
                        item[f'old_{metric}'] = group[f'{metric}_reference'].median()
                        item[f'new_{metric}'] = group[f'{metric}_comparison'].median()
                        item[f'paired_delta_{metric}'] = group[f'delta_{metric}'].median()
                    rows.append(item)
        publish(self.root / '与上一开发运行对照.csv', rows)

    def migrations(self):
        self.mark('05_源域时间测试及全球冻结迁移','RUNNING')
        source_windows=pd.DataFrame([dict(station_id=b.station,test_start=cfg.PRIMARY[0],test_end=cfg.PRIMARY[1],
                        weather_start=cfg.COMMON_HISTORY[0],window_type='source-time-test') for b in self.source]).set_index('station_id')
        for name,(model,scale) in self.models.items():
            representatives_set={b.station for b in self.representatives}
            warm_folder=self.folders[1]/'best_weight_warmup'
            if model.kind != 'LSTM':
                warmup_acceptance(model, self.representatives, scale, warm_folder, self.source)
            windows=source_windows.loc[[b.station for b in (self.us if name.startswith('US-') else self.source)]]
            # 源域时间泛化单独目录，绝不与独立目标混算。
            self.source_scores[name] = run_collection(model,self.source_store,windows,scale,
                            self.folders[11]/'源域时间泛化',self.source,representatives_set)
        for name,(model,scale) in self.models.items():
            self.dynamic[name]=run_collection(model,self.target,self.windows,scale,self.folders[7],self.source,self.target_representatives,weather_store=self.mother)
        self.mark('05_源域时间测试及全球冻结迁移','DONE',candidate_targets=len(self.windows),
                  source_effective={n:len(f) for n,f in self.source_scores.items()},
                  target_effective={n:len(f) for n,f in self.dynamic.items()})

    def historical_migrations(self):
        self.mark('06_历史模型统一对照','RUNNING')
        history = historical_replay(self.assets, self.us, self.folders[1], self.device)
        passed = {row['model'] for row in history if row['match']}
        for kind in ('LSTM','C77','C70','HydroMoE'):
            if kind not in passed:
                print(f'WARN historical {kind} 未通过档案复现核对', flush=True)
                continue
            model=LegacyModel(self.assets,kind,self.device)
            for p in model.parameters():p.requires_grad_(False)
            scale=None if kind=='C77' else self.assets.scales[kind]
            self.models[model.name]=(model,scale)
            model.weight_identity=digest(self.assets.weights[kind][0]) if kind!='C77' else digest(self.assets.k.PARAMETERS)
            self.dynamic[model.name]=run_collection(model,self.target,self.windows,scale,self.folders[7],self.source,self.target_representatives,weather_store=self.mother)
        counts = {n:len(f) for n,f in self.dynamic.items() if n.startswith('US-Legacy')}
        self.mark('06_历史模型统一对照','DONE' if len(counts)==4 and all(counts.values()) else 'QUARANTINED',
                  parameter_protocol='source1599_static_nearest1', effective_counts=counts)

    def china(self):
        self.mark('07_中国独立验证','RUNNING')
        if not cfg.CHINA.exists():
            self.mark('07_中国独立验证','QUARANTINED',reason='中国输入库不存在');return
        try:store=Store(cfg.CHINA,self.assets)
        except ProtocolError as e:
            self.mark('07_中国独立验证','QUARANTINED',reason=str(e));return
        provenance=json.loads(cfg.CHINA_AUDIT.read_text(encoding='utf-8-sig')) if cfg.CHINA_AUDIT.exists() else {}
        verified=store.meta.get('source_status')=='SOURCE_VERIFIED' and provenance.get('source_status')=='SOURCE_VERIFIED'
        folder=self.folders[10]/('正式独立验证' if verified else '辅助验证_来源未确认')
        folder.mkdir(parents=True,exist_ok=True)
        windows=china_windows(store,folder)
        if not windows.empty:
            known_clusters = set(self.spatial.reindex([b.station for b in self.source]).cluster.dropna())
            source_overlap = set(windows.index) & set(self.source_store.index)
            cluster_overlap = set(self.spatial.reindex(windows.index).loc[lambda f: f.cluster.isin(known_clusters)].index)
            excluded = sorted(source_overlap | cluster_overlap)
            publish(folder / 'china_overlap_quarantine.json', excluded)
            windows = windows.drop(excluded)
        if windows.empty:
            self.mark('07_中国独立验证','QUARANTINED',reason='无五年候选，来源与输入不伪造');return
        frames = {label:run_collection(model,store,windows,scale,folder,self.source,())
                  for label,(model,scale) in self.models.items()}
        counts = {label:len(frame) for label,frame in frames.items()}
        common = common_replays(frames)
        if not common.empty:
            summarize_results([common], folder / '共同队列')
        self.mark('07_中国独立验证','DONE' if verified and not common.empty else 'QUARANTINED',
                  source_verified=verified, effective_counts=counts,
                  common_sites=common.station_id.nunique() if not common.empty else 0,
                  scope='正式独立验证' if verified else '来源未确认的辅助验证')

    def interventions(self):
        self.mark('08_七过程反事实干预','RUNNING')
        effects=run_interventions(self.models,self.target,self.windows,self.source,self.folders[8],
                                 self.target_representatives,self.dynamic,self.mother)
        self.mark('08_七过程反事实干预','DONE',rows=len(effects),groups_per_model=14)

    def temporal(self):
        self.mark('09_双时间窗口迁移','RUNNING')
        mother=self.mother;accepted=[]
        for sid in tqdm(sorted(self.windows.index),desc='Paired time-window qualification',unit='basin',mininterval=10):
            valid=True
            for start,end in (cfg.PRIMARY,cfg.SECOND):
                frame=mother.read(sid,start,end,['Runoff'])
                if not np.array_equal(frame.Date.to_numpy(dtype='datetime64[D]'),days(start,end)):
                    valid=False;break
                q=frame.Runoff.to_numpy()
                if not np.isfinite(q).all() or (q<0).any():valid=False;break
                qc=quality_function()(frame.Date,q)
                if qc['exclude_zero_fraction'] or qc['exclude_long_low']:valid=False;break
            if valid:accepted.append(sid)
        publish(self.folders[9]/'paired_qualified_ids.json',accepted)
        if not accepted:
            self.mark('09_双时间窗口迁移','QUARANTINED',reason='无同站双五年合规流域');return
        outputs={};common=None
        for label,(model,scale) in self.models.items():
            frames=[]
            for number,period in enumerate((cfg.PRIMARY,cfg.SECOND),1):
                windows=pd.DataFrame([dict(station_id=sid,test_start=period[0],test_end=period[1],
                       weather_start=cfg.TARGET_DATA_START,window_type=f'Window {number}') for sid in accepted]).set_index('station_id')
                frame=run_collection(model,mother,windows,scale,self.folders[9]/f'Window_{number}',self.source,self.target_representatives)
                frames.append(frame)
                available = set(zip(frame.station_id, frame.weather_start)) if not frame.empty else set()
                common = available if common is None else common & available
            outputs[label]=frames
        common = common or set()
        publish(self.folders[9]/'common_valid_paired_ids.json',sorted(sid for sid,_ in common))
        cohort = pd.DataFrame(sorted(common), columns=['station_id','weather_start'])
        paired_summaries=[]
        for label,(first,second) in outputs.items():
            if first.empty or second.empty:continue
            keys = ['station_id', 'weather_start']
            pair = paired(first.merge(cohort, on=keys), second.merge(cohort, on=keys), on=keys)
            publish(self.folders[9]/f'{label}_paired_changes.csv',pair)
            for metric in ('NSE','KGE'):
                values=pair[[f'{metric}_reference',f'{metric}_comparison',f'delta_{metric}']].dropna()
                paired_summaries.append(dict(model=label, metric=metric, n=len(values),
                    window_1=values[f'{metric}_reference'].median(),window_2=values[f'{metric}_comparison'].median(),
                    paired_delta=values[f'delta_{metric}'].median()))
        publish(self.folders[9]/'paired_window_medians.csv',paired_summaries)
        self.mark('09_双时间窗口迁移','DONE' if common else 'QUARANTINED',qualified=len(accepted),common_valid_paired=len(common))

    def summary(self):
        self.mark('10_综合结果审计','RUNNING')
        use=['Station_ID','country','continent','koppen_group']
        metadata=pd.read_csv(cfg.STATIONS,usecols=use,dtype={'Station_ID':str}).rename(columns={'Station_ID':'station_id'}).set_index('station_id')
        summarize_results(list(self.dynamic.values()),self.folders[11],metadata)
        summarize_results(list(self.source_scores.values()),self.folders[11]/'源域时间泛化',metadata)
        for label, frames in (('正式五模型', {n:self.dynamic[n] for n in cfg.MODELS}),
                              ('新旧共同队列', self.dynamic), ('源域时间共同队列', self.source_scores)):
            common = common_replays(frames)
            if not common.empty:
                summarize_results([common], self.folders[11]/label, metadata)
        cohorts = []
        for reference, comparison in [('US-Legacy-'+kind, 'Global-'+('' if kind=='LSTM' else 'dPL-')+kind)
                                      for kind in ('LSTM','C77','C70','HydroMoE')] + [
                                      ('US-Legacy-HydroMoE','US-dPL-HydroMoE'),
                                      ('US-dPL-HydroMoE','Global-dPL-HydroMoE')]:
            if reference in self.dynamic and not self.dynamic[reference].empty and not self.dynamic[comparison].empty:
                frame = paired(self.dynamic[reference], self.dynamic[comparison], on=REPLAY_KEYS)
                frame = frame.merge(metadata.reset_index(), on='station_id', how='left', validate='many_to_one')
                publish(self.folders[11]/'历史共同队列'/f'{reference}_vs_{comparison}.csv',frame)
                cohorts.append(dict(reference=reference, comparison=comparison, stations=len(frame),
                                    reference_NSE=frame.NSE_reference.median(),
                                    comparison_NSE=frame.NSE_comparison.median(),
                                    paired_delta_NSE=frame.delta_NSE.median(), paired_delta_KGE=frame.delta_KGE.median()))
        publish(self.folders[11]/'历史共同队列汇总.csv',cohorts)
        failed={k:v for k,v in self.status.items() if v['status'] in ('FAILED','QUARANTINED')}
        self.mark('10_综合结果审计','DONE',models=len(self.models),issues=failed)
        self.mark('overall','COMPLETE_WITH_QUARANTINE' if failed else 'COMPLETE',seconds=time.perf_counter()-self.started)

    def execute(self):
        with process_lock(self.root/'execution.lock'):
            identity_file = self.root / 'run_identity.json'
            if identity_file.exists():
                existing = json.loads(identity_file.read_text(encoding='utf-8'))
                key = existing.pop('signature')
                if key != self.key or signature(existing) != self.key:
                    raise ProtocolError('既有运行身份不符')
            else:
                publish(identity_file, self.provenance | {'signature': self.key})
            self.mark('overall','RUNNING',pid=os.getpid(),python=sys.executable)
            try:
                self.audit()
                self.preflight()
                self.train_models()
                if cfg.RUN_MODE == 'development':
                    self.compare_development()
                    publish(self.root / 'development_lock.json', dict(method=self.method, signature=self.key,
                            acceptance=self.acceptance, models=list(self.models), max_updates=cfg.MAX_UPDATES,
                            validation_interval=cfg.VALIDATE_EVERY,
                            selection='NSE median then paired SWAD with configured temporal tolerance',
                            validation_rule='development spatial; full temporal'))
                    self.mark('overall', 'COMPLETE', seconds=time.perf_counter() - self.started,
                              mode='development', formal_transfer='awaiting full mode')
                    return
                self.migrations()
                for label,action in (('07_中国独立验证',self.china),('06_历史模型统一对照',self.historical_migrations),
                                     ('08_七过程反事实干预',self.interventions),('09_双时间窗口迁移',self.temporal)):
                    try:action()
                    except Exception as exc:
                        self.mark(label,'FAILED',reason=str(exc));traceback.print_exc()
                self.summary()
            except KeyboardInterrupt:
                for stage, record in list(self.status.items()):
                    if stage != 'overall' and record['status'] == 'RUNNING':
                        self.mark(stage, 'INTERRUPTED', reason='keyboard interrupt')
                self.mark('overall', 'INTERRUPTED', reason='keyboard interrupt')
            except Exception as exc:
                for stage, record in list(self.status.items()):
                    if stage != 'overall' and record['status'] == 'RUNNING':
                        self.mark(stage, 'FAILED', reason=str(exc))
                self.mark('overall', 'FAILED', reason=str(exc))
                raise


def main():
    parser = argparse.ArgumentParser(description="HydroMoE Basin Transfer")
    parser.add_argument("--check-config", action="store_true", help="Check required external files without training.")
    parser.add_argument("--check-assets", action="store_true", help="Verify the historical assets and checkpoint identities on CPU.")
    parser.add_argument("--check-backend", action="store_true", help="Verify the CUDA backend, binary and acceptance record without training.")
    args = parser.parse_args()
    mode = cfg.check_inputs()
    if args.check_config:
        print(f"OK external configuration and required paths, mode={mode}")
        return
    if args.check_assets or args.check_backend:
        assets = Assets()
        if assets.errors:
            raise ProtocolError(f"Historical asset verification failed: {assets.errors}")
        print(f"OK historical assets, stations={len(assets.cohort)}")
        if args.check_backend:
            if mode != "full" or not torch.cuda.is_available():
                raise ProtocolError("Backend verification requires full mode and a CUDA device.")
            torch.backends.cuda.matmul.allow_tf32 = False
            torch.backends.cudnn.allow_tf32 = False
            checked_backend(assets)
            print("OK CUDA backend and acceptance identities")
        return
    job=Execution()
    with (job.root / 'execution.log').open('a', encoding='utf-8', buffering=1) as log:
        with redirect_stdout(Tee(sys.stdout, log)), redirect_stderr(Tee(sys.stderr, log)):
            print(f'INFO signature={job.key} RUN_MODE={cfg.RUN_MODE} MODELS={cfg.MODELS} '
                  f'GPU={torch.cuda.get_device_name()} VRAM={torch.cuda.get_device_properties(0).total_memory/2**30:.2f}GiB '
                  f'CPU_threads={torch.get_num_threads()} core_files={len(list(cfg.ROOT.glob("*.py")))}', flush=True)
            job.execute()


if __name__=='__main__':
    main()
