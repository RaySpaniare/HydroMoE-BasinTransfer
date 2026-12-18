# -*- coding: utf-8 -*-
"""
@File    :   models.py
@Time    :   2026-12-01
@Desc    :   独立导入冻结的水文模型与公式，按正式运行清单、权重哈希及模型结构匹配资产。支持以原始状态方程实施单过程干预。
@Notice  :   使用天地窥奥（3.11）环境。写入仅限本工程的结果目录。
"""

import ast
import builtins
from contextvars import ContextVar
from functools import lru_cache
import hashlib
import json
from pathlib import Path
import sys
from types import ModuleType

import numpy as np
import pandas as pd
import torch

import config as cfg


def json_read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def digest(path):
    with path.open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def identity(path):
    path = Path(path)
    if not path.exists():
        return {"path": str(path), "missing": True}
    stat = path.stat()
    result = dict(path=str(path), size=stat.st_size, mtime_ns=stat.st_mtime_ns)
    if path.is_file() and stat.st_size < 30_000_000:
        result["sha256"] = digest(path)
    return result


@lru_cache(maxsize=None)
def legacy(project, name):
    """旧项目模块在独立命名空间中执行，不修改 sys.path 或写入 pycache。"""
    root = project / "代码"
    source = root / f"{name}.py"
    qualified = f"_transfer_{'hydro' if project == cfg.HYDRO else 'knowledge'}_{name}"
    if qualified in sys.modules:
        return sys.modules[qualified]
    module = ModuleType(qualified)
    module.__file__ = str(source)

    def local_import(module_name, globals=None, locals=None, fromlist=(), level=0):
        if not level and module_name in {
            "config", "data", "evaluate", "evaluation", "models", "lstm",
            "pbm_torch", "training", "frozen_pbm_core",
        } and (root / f"{module_name}.py").is_file():
            return legacy(project, module_name)
        return builtins.__import__(module_name, globals, locals, fromlist, level)

    module.__dict__["__builtins__"] = dict(vars(builtins), __import__=local_import)
    sys.modules[qualified] = module
    try:
        exec(compile(source.read_bytes(), str(source), "exec"), module.__dict__)
    except BaseException:
        sys.modules.pop(qualified, None)
        raise
    return module


@lru_cache(maxsize=None)
def legacy_functions(path, names, constants):
    """只加载绘图脚本中用于正式评价的纯函数。"""
    tree = ast.parse(path.read_text(encoding="utf-8-sig"), filename=str(path))
    selected = [node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name in names]
    if {node.name for node in selected} != set(names):
        raise ValueError(f"正式函数缺失 {path}")
    scope = dict(np=np, PCT=100)
    for node in tree.body:
        if isinstance(node, ast.Assign):
            assigned = {item.id for target in node.targets for item in ast.walk(target) if isinstance(item, ast.Name)}
            if assigned and assigned <= set(constants):
                exec(compile(ast.Module(body=[node], type_ignores=[]), str(path), "exec"), scope)
    exec(compile(ast.Module(body=selected, type_ignores=[]), str(path), "exec"), scope)
    return scope


def matched_weight(paths, checksum, preferred=None):
    candidates = list(paths)
    if preferred is not None and preferred in candidates:
        candidates.remove(preferred)
        candidates.insert(0, preferred)
    for path in candidates:
        if digest(path) == checksum:
            return path
    raise ValueError(f"无权重匹配正式 SHA256 {checksum}")


class Assets:
    def __init__(self, hydro_gate_mode=None):
        self.hydro_gate_mode = cfg.HYDROMOE_GATE_MODE if hydro_gate_mode is None else hydro_gate_mode
        self.k = legacy(cfg.KNOWLEDGE, "config")
        self.h = legacy(cfg.HYDRO, "config")
        self.pbm = legacy(cfg.KNOWLEDGE, "pbm_torch")
        self.hmodel = legacy(cfg.HYDRO, "models")
        self.names = self.pbm.PARAM_NAMES
        self.dynamics = self.k.DYNAMICS
        self.static = self.k.STATIC_SOURCE_COLUMNS
        self.features = self.k.STATIC_FEATURES
        if (self.dynamics, self.features) != (self.h.DYNAMICS, self.h.STATIC_FEATURES):
            raise ValueError("旧工程输入配置不一致")
        self.train = tuple(str(x) for x in (np.datetime64(self.k.HISTORY_START) + self.k.WARMUP, self.k.TRAIN_END))
        self.val = (self.k.VALIDATION_START, self.k.VALIDATION_END)
        self.test = (self.k.TEST_START, self.k.TEST_END)
        self.cohort = sorted(json_read(self.k.COHORT)["ids"])
        ha = self.h.OUTPUT / "数据/审计"
        ka = self.k.ROOT / "input_audit.json"
        run = self.k.CHECKPOINTS / "run_identity.json"
        hc = ha / "运行配置与版本哈希.json"
        hs = ha / "运行环境及尺度.json"
        hi = ha / "训练身份.json"
        k_audit, k_run = json_read(ka), json_read(run)
        h_identity = json_read(hi)["protocol"]
        self.hcfg = json_read(hc)["config"]
        self.kcfg = dict(self.hcfg, early_stop_delta=self.k.EARLY_STOP_MIN_DELTA,
                         learning_rate=self.k.LEARNING_RATE, weight_decay=self.k.WEIGHT_DECAY,
                         grad_clip=self.k.GRAD_CLIP)
        if (len(set(self.cohort)) != len(self.cohort) or len(self.cohort) != cfg.US_COUNT
                or self.cohort != sorted(h_identity["ids"]) or self.cohort != sorted(k_audit["cohort"]["included_ids"])):
            raise ValueError("两旧工程的正式训练流域身份不一致")
        scale_k = dict(static=k_run["runtime"]["static_preprocessing"],
                       dynamic={part: [k_run["runtime"]["feature_scaler"][name][i] for name in self.dynamics]
                                for i, part in enumerate(("mean", "std"))})
        self.scales = {"LSTM": scale_k, "C70": scale_k, "HydroMoE": json_read(hs)}
        for key, scaler in self.scales.items():
            s = scaler["static"]
            if (s["feature_columns"] != list(self.features) or s["climate_period"] != list(self.train)
                    or s["normalization_station_count"] != len(self.cohort)):
                raise ValueError(f"{key} 归一化窗口或实际流域数不符")
        if k_audit["full_blockers"] or tuple(k_audit["temporal_protocol"]["test"]) != self.test:
            raise ValueError("知识性投毒正式输入审计未通过")
        cal = json_read(self.k.CALIBRATION_AUDIT)
        self.calibration_notes = cal["application_use"]
        cal_cfg = cal["configuration"]
        self.spec = cal_cfg["parameter_spec"]
        self.bounds = np.asarray([self.spec[n]["边界"] for n in self.names])
        self.logs = np.asarray([self.spec[n]["变换"] == "log" for n in self.names])
        frame = pd.read_parquet(self.k.PARAMETERS, columns=["station_id", "model_version", "run_id", "train_last_valid",
                                                           "canopy_cover", "parameters_unit", *self.names]).set_index("station_id", verify_integrity=True)
        selected = frame.loc[self.cohort]
        self.parameters = selected.loc[:, self.names]
        self.local_reference_ok = bool(self.calibration_notes and cal_cfg["train_dates"][-1] < self.test[0]
                                       and pd.to_datetime(selected.train_last_valid).notna().all()
                                       and (pd.to_datetime(selected.train_last_valid) < self.test[0]).all())
        if (cal["mode"] != "FULL_CALIBRATION" or set(selected.model_version) != {"M0"}
                or set(selected.run_id) != {cal["run_id"]} or not self.local_reference_ok
                or not np.array_equal(self.bounds, np.asarray(list(self.pbm.PARAM_RANGES.values())))
                or dict(self.pbm.PARAM_RANGES) != dict(self.hmodel.PARAM_RANGES)
                or not np.isfinite(self.parameters).all().all()
                or np.any((self.parameters.values < self.bounds[:, 0]) | (self.parameters.values > self.bounds[:, 1]))):
            raise ValueError("CMA-ES 参数率定身份、监督窗口、范围或终态无效")
        self.frozen_cover = selected.canopy_cover
        self.weights, self.reference, self.errors = {}, {}, {}
        paths = [ka, run, hc, hs, hi, self.k.COHORT, self.k.COHORT_QC, self.k.PARAMETERS,
                 self.k.CALIBRATION_AUDIT, self.k.FORMAL_DAILY]
        paths.extend(p for root in (self.k.ROOT, self.h.CODE_DIR) for p in root.glob("*.py"))
        paths.append(cfg.KNOWLEDGE / "图表绘制/过程失真.py")
        records = {}
        for path in self.k.CHECKPOINTS.glob("*.json"):
            status = json_read(path)
            if not isinstance(status, dict):
                continue
            e = status.get("experiment")
            if not isinstance(e, dict) or status.get("status") not in {"DONE", "FIXED_PBM"}:
                continue
            mask = e.get("mask")
            key = "LSTM" if mask is None and e.get("experiment_name") == "LSTM" else {0: "C70", self.k.ALL_FIXED: "C77"}.get(mask)
            if key:
                if key in records:
                    raise ValueError(f"旧工程正式结果身份不唯一 {key}")
                records[key] = (path, status)
        for name in ("LSTM", "C70", "C77", "HydroMoE"):
            try:
                if name == "HydroMoE":
                    choices = [n for n, mode in self.h.NEURAL_MODELS.items() if mode == self.hydro_gate_mode]
                    label, = choices
                    lock = ha / f"{label}_训练锁定.json"
                    status = json_read(lock)
                    pool = self.h.OUTPUT / "数据/模型"
                    candidate = matched_weight(pool.glob("*.pt"), status["best_checkpoint_sha256"])
                    bundle = torch.load(candidate, map_location="cpu", weights_only=True)
                    if (bundle["fingerprint"], bundle["epoch"]) != (status["fingerprint"], status["best_epoch"]):
                        raise ValueError("HydroMoE checkpoint 元数据与锁定记录不符")
                    self.weights[name] = (candidate, bundle["model"])
                    paths.extend((lock, candidate))
                    self.reference[name] = self.h.OUTPUT / f"数据/逐日结果/{label}_test.parquet"
                else:
                    path, status = records[name]
                    paths.append(path)
                    self.reference[name] = self.k.OUTPUT / status["prediction_file"]
                    if name == "C77":
                        if status["checkpoint"] or status.get("parameter_coverage") != 1:
                            raise ValueError("C77 结果记录与全物理掩码不符")
                        continue
                    candidate = matched_weight(self.k.CHECKPOINTS.glob("*.pt"), status["checkpoint_sha256"],
                                               self.k.CHECKPOINTS / Path(status["checkpoint"]).name)
                    bundle = torch.load(candidate, map_location="cpu", weights_only=True)
                    if (bundle["experiment"], bundle["signature"], bundle["loss_name"]) != (
                            status["experiment"], status["signature"], status["loss_name"]):
                        raise ValueError("权重实验、损失或签名不匹配")
                    if k_run["signature"] != status["signature"]:
                        raise ValueError("归一化尺度的运行记录与权重签名不一致")
                    self.kcfg["loss_name"] = status["loss_name"]
                    self.weights[name] = (candidate, bundle["best_weights"])
                    paths.append(candidate)
                self.make_legacy(name, "cpu")
            except (KeyError, ValueError, TypeError, RuntimeError, OSError) as error:
                self.errors[name] = str(error)
                self.weights.pop(name, None)
        paths.extend(self.reference.values())
        self.files = {str(p): identity(p) for p in dict.fromkeys(paths)}

    def make_legacy(self, name, device):
        if name == "HydroMoE":
            h = self.hcfg
            model = self.hmodel.HydroMoE(len(self.dynamics), len(self.features), h["hidden"],
                                        h["encoder_layers"], h["encoder_dropout"], h["encoder_forget_bias"],
                                        self.hydro_gate_mode, h["expert_dropout"])
            attach_intervention(model, self.hmodel)
        else:
            mask = {"LSTM": None, "C70": 0, "C77": self.k.ALL_FIXED}[name]
            model = legacy(cfg.KNOWLEDGE, "lstm").RegionalModel(mask)
        if name != "C77":
            model.load_state_dict(self.weights[name][1], strict=True)
        return model.to(device)


# 在模型实例的门控输出处施加过程覆盖，保留原有日步和状态递推。
def attach_intervention(model, implementation):
    model.intervention = {}
    if model.gate_mode == "G1":
        weights = model.gate.weights

        def selective_weights(projected):
            original = weights(projected)
            overrides = model.intervention
            if not overrides:
                return original
            processes = list(original.unbind(-1))
            for index, value in overrides.items():
                natural = processes[index]
                if isinstance(value, tuple):
                    forced, weight = value
                    processes[index] = torch.where(forced[:, None], weight[:, None].to(natural), natural)
                else:
                    processes[index] = torch.full_like(natural, value)
            return torch.stack(processes, dim=-1)

        model.gate.weights = selective_weights

    if model.gate_mode == "G3":
        attach_feedback_intervention(model)
    install_capture(implementation)


def attach_feedback_intervention(model):
    day = model.gate.day

    def selective(projected, storage, capacity, parameters=None):
        original = day(projected, storage, capacity, parameters)
        overrides = model.intervention
        if not overrides:
            return original

        def route(index, *auxiliary):
            if index in overrides:
                value = overrides[index]
                if isinstance(value, tuple):
                    forced, weight = value
                    return torch.where(forced, weight, original(index, *auxiliary))
                return torch.full_like(capacity, value)
            return original(index, *auxiliary)
        return route

    model.gate.day = selective


CAPTURE = ContextVar("transfer_candidate_trace", default=None)


@lru_cache(maxsize=None)
def install_capture(implementation):
    original = implementation.mix_flux

    def capture(physical, available, local_state, logit, state_weights, weight, diagnostics=False):
        target = CAPTURE.get()
        if target is None or not diagnostics:
            return original(physical, available, local_state, logit, state_weights, weight, diagnostics)
        neural = implementation.neural_flux(available, local_state, logit, state_weights)
        target.append(torch.stack((physical, neural), dim=-1))
        return torch.lerp(physical, neural, weight), (neural - physical).abs()

    implementation.mix_flux = capture


def forward(name, model, x, static, forcing, coefficients, state=None, diagnostics=False, capture_candidates=True):
    if name == "HydroMoE":
        captured = [] if diagnostics and capture_candidates else None
        token = CAPTURE.set(captured)
        try:
            q, trace, state = model(x, static, forcing, coefficients, state, diagnostics)
        finally:
            CAPTURE.reset(token)
        if captured is not None:
            n = forcing.shape[1]
            # 正式物理顺序为 F1/F3/F2/F4/F5/F6/F7，重排为论文过程编号。
            candidates = torch.stack(captured, dim=1).reshape(len(x), n, 7, 2)[:, :, [0, 2, 1, 3, 4, 5, 6]]
            trace = torch.cat((trace, candidates.flatten(-2)), dim=-1)
        return q, trace, state
    features = None if name == "C77" else torch.cat((x, static[:, None].expand(-1, x.shape[1], -1)), -1)
    # 知识性投毒原训练沿用 cuDNN RNN 的默认 TF32，显式保持其计算口径。
    # 物理水量核由原实现强制使用 FP64。
    if name == "C77":
        out, state = model(features, forcing, coefficients[:, :-1], coefficients[:, -1], state, diagnostics)
    else:
        with torch.backends.cudnn.flags(enabled=True, benchmark=False, deterministic=True, allow_tf32=True):
            out, state = model(features, forcing, coefficients[:, :-1], coefficients[:, -1], state, diagnostics)
    if diagnostics and name != "LSTM":
        pbm = legacy(cfg.KNOWLEDGE, "pbm_torch")
        return out[..., pbm.Q_INDEX], out, state
    return out, None, state


class StaticEncoder(torch.nn.Module):
    """原合法连续特征的源域分位数编码。重复分位数对应确定性的零宽阶梯。"""

    def __init__(self, feature_count, noise, dropout):
        super().__init__()
        nn = torch.nn
        self.noise = noise
        self.register_buffer('knots', torch.zeros(feature_count, cfg.PLE_BINS + 1))
        self.projection = nn.Sequential(nn.Linear(feature_count * cfg.PLE_BINS, cfg.STATIC_DIM),
                                        nn.LayerNorm(cfg.STATIC_DIM), nn.SiLU(),
                                        nn.Dropout(dropout))

    def forward(self, static):
        if self.training and self.noise:
            static = static + torch.randn_like(static) * self.noise
        distance = static.unsqueeze(-1) - self.knots[:, :-1]
        width = self.knots.diff(dim=-1)
        safe_width = torch.where(width > 0, width, 1)
        encoded = torch.where(width > 0, (distance / safe_width).clamp(0, 1),
                              (distance > 0).to(distance.dtype))
        return self.projection(encoded.flatten(1))


class RegionalEncoder(torch.nn.Module):
    """重建原正式的显式层间 dropout 和各层连续状态接口。"""

    def __init__(self, assets):
        super().__init__()
        nn = torch.nn
        k = assets.k
        widths = (len(assets.dynamics) + cfg.STATIC_DIM,) + (k.HIDDEN,) * (k.LAYERS - 1)
        self.layers = nn.ModuleList(nn.LSTM(width, k.HIDDEN, batch_first=True) for width in widths)
        self.dropout = nn.Dropout(k.LSTM_DROPOUT)
        with torch.no_grad():
            for layer in self.layers:
                layer.bias_ih_l0[k.HIDDEN:2 * k.HIDDEN].fill_(k.FORGET_BIAS)

    def forward(self, x, state):
        hidden, cells = [], []
        for i, layer in enumerate(self.layers):
            if i:
                x = self.dropout(x)
            initial = None if state is None else (state[0][i:i + 1], state[1][i:i + 1])
            x, (h, c) = layer(x, initial)
            hidden.append(h)
            cells.append(c)
        return x, (torch.cat(hidden), torch.cat(cells))


class RegionalCore(torch.nn.Module):
    def __init__(self, assets, kind):
        super().__init__()
        nn = torch.nn
        self.encoder = RegionalEncoder(assets)
        k = assets.k
        if kind == 'LSTM':
            self.head = nn.Sequential(nn.LayerNorm(k.HIDDEN), nn.Dropout(k.HEAD_DROPOUT),
                                      nn.Linear(k.HIDDEN, k.HIDDEN // 2), nn.GELU(),
                                      nn.Dropout(k.HEAD_DROPOUT), nn.Linear(k.HIDDEN // 2, 1))
        else:
            width = k.HIDDEN + len(assets.dynamics)
            self.head = nn.Sequential(nn.LayerNorm(width), nn.Dropout(k.HEAD_DROPOUT),
                                      nn.Linear(width, len(k.FORMULAS)))
            self.state_weights = nn.Parameter(torch.zeros(len(k.FORMULAS), 2))
        nn.init.xavier_uniform_(self.head[-1].weight, gain=.2)
        nn.init.constant_(self.head[-1].bias, 0. if kind == 'LSTM' else -2.)


class ResidualDPL(torch.nn.Module):
    """静态属性生成15维有界参数；有界变换保留FP64梯度。"""
    def __init__(self, assets):
        super().__init__()
        nn = torch.nn
        self.skip = nn.Linear(cfg.STATIC_DIM, 15, bias=False)
        first, second = cfg.PARAMETER_HEAD_WIDTHS
        self.residual = nn.Sequential(nn.Linear(cfg.STATIC_DIM, first), nn.SiLU(),
                                      nn.Linear(first, second), nn.SiLU(), nn.Linear(second, 15))
        self.global_latent = nn.Parameter(torch.zeros(15))
        nn.init.normal_(self.skip.weight, std=cfg.PARAMETER_HEAD_INIT_STD)
        nn.init.normal_(self.residual[-1].weight, std=cfg.PARAMETER_HEAD_INIT_STD)
        nn.init.zeros_(self.residual[-1].bias)
        lo, hi = assets.bounds.T.copy()
        lo[assets.logs], hi[assets.logs] = np.log(lo[assets.logs]), np.log(hi[assets.logs])
        self.register_buffer('lower', torch.tensor(lo, dtype=torch.float64))
        self.register_buffer('span', torch.tensor(hi-lo, dtype=torch.float64))
        self.register_buffer('logarithmic', torch.tensor(assets.logs))

    def latent(self, static):
        return (self.skip(static) + self.residual(static) + self.global_latent).double()

    def forward(self, static):
        z = self.latent(static).sigmoid()
        value = self.lower + self.span*z
        return torch.where(self.logarithmic, value.exp(), value)


class DPLModel(torch.nn.Module):
    """复用原神经结构和日步方程，修复原冻结参数接口的detach。"""
    def __init__(self, assets, name, device):
        super().__init__()
        self.name = name
        self.kind = name.split('-')[-1]
        noise, dropout = (0., 0.) if self.kind == 'C77' else (cfg.STATIC_NOISE, cfg.STATIC_DROPOUT)
        self.static_encoder = StaticEncoder(len(assets.features), noise, dropout)
        if self.kind == 'HydroMoE':
            h = assets.hcfg
            self.core = assets.hmodel.HydroMoE(len(assets.dynamics), cfg.STATIC_DIM, h["hidden"],
                                               h["encoder_layers"], h["encoder_dropout"],
                                               h["encoder_forget_bias"], assets.hydro_gate_mode,
                                               h["expert_dropout"])
            attach_intervention(self.core, assets.hmodel)
        elif self.kind == 'C77':
            self.core = torch.nn.Identity()
        else:
            self.core = RegionalCore(assets, self.kind)
        self.parameter_net = None if self.kind == 'LSTM' else ResidualDPL(assets).to(device)
        self.assets = assets
        self.day_step = bounded_day_step(assets.pbm)
        bounded_hydro_step(assets.hmodel)
        self.warm_gate = False
        self._intervention = {}
        self._execution_scans = {}
        self.inactive = (['s_wilt_frac', 'k_drain', 'lag_srf', 'lag_int', 'k_perc',
                          'lag_gw', 'beta_t', 'gamma_t', 'delta_et'] if self.kind == 'C70' else [])

    @property
    def intervention(self):
        return self._intervention

    @intervention.setter
    def intervention(self, value):
        self._intervention = value
        if self.kind == 'HydroMoE':
            self.core.intervention = {i: .5 for i in range(7)} if self.warm_gate else value

    def set_training_step(self, completed):
        self.warm_gate = self.kind == 'HydroMoE' and completed < cfg.GATE_WARMUP_UPDATES
        self.intervention = self._intervention
        if self.kind == 'HydroMoE':
            for parameter in self.core.gate.parameters():
                parameter.requires_grad_(not self.warm_gate)

    @staticmethod
    def _pad_replay(value, dimension=0):
        missing = cfg.LSTM_REPLAY_BATCH - value.shape[dimension]
        if missing < 0:
            raise ValueError('LSTM冻结回放批次超过已验收形状')
        if missing == 0:
            return value
        shape = list(value.shape)
        shape[dimension] = missing
        first = value.narrow(dimension, 0, 1)
        return torch.cat((value, first.expand(shape)), dimension)

    def encode_static(self, static):
        if self.kind == 'LSTM' and not self.training:
            return self.static_encoder(self._pad_replay(static))[:len(static)]
        return self.static_encoder(static)

    def theta(self, embedding):
        return self.parameter_net(embedding) if self.parameter_net is not None else None

    def bind_execution(self, plan):
        from engine import HydroScanEngine

        if getattr(self,'execution_frozen',False):
            raise RuntimeError('计算后端已经冻结')
        for role in ('training','validation','migration','intervention'):
            choice = plan.get(role)
            if choice and choice['backend'].startswith('fused_'):
                self._execution_scans[role] = HydroScanEngine(
                    self,choice['backend'],block_size=choice['block_size'],
                    layout=choice['layout'],fmad=choice['fmad'])
        self.execution_frozen = True

    def forward(self, x, static, forcing, cover, state=None, diagnostics=False, theta=None, capture_candidates=True):
        role = 'training' if self.training else 'validation'
        calculation = self._execution_scans.get(role,self._eager_forward)
        return calculation(x,static,forcing,cover,state,diagnostics,theta,capture_candidates)

    def _eager_forward(self, x, static, forcing, cover, state=None, diagnostics=False, theta=None,
                       capture_candidates=True):
        if self.kind == 'HydroMoE':
            coefficients = torch.cat((theta, cover[:, None].double()), -1)
            return forward(self.kind, self.core, x, static, forcing, coefficients, state, diagnostics, capture_candidates)
        recurrent, storage = state if state is not None else (None, None)
        context = None
        if self.kind != 'C77':
            features = torch.cat((x, static[:, None].expand(-1, x.shape[1], -1)), -1)
            if self.kind == 'LSTM' and not self.training:
                count = len(features)
                initial = None if recurrent is None else tuple(self._pad_replay(v, 1) for v in recurrent)
                hidden, recurrent = self.core.encoder(self._pad_replay(features), initial)
                q = torch.nn.functional.softplus(self.core.head(hidden).squeeze(-1).float())
                return q[:count], None, (tuple(v[:, :count] for v in recurrent), None)
            hidden, recurrent = self.core.encoder(features, recurrent)
            if self.kind == 'LSTM':
                q = torch.nn.functional.softplus(self.core.head(hidden).squeeze(-1).float())
                return q, None, (recurrent, None)
            context = self.core.head(torch.cat((hidden, x), -1)).double()
        p = self.assets.pbm
        pars = theta.double().unbind(-1)
        storage = tuple(torch.zeros_like(cover, dtype=torch.float64) for _ in range(6)) if storage is None else storage
        rows = []
        for day, weather in enumerate(forcing.double().unbind(1)):
            row, storage = self.day_step(weather.unbind(-1), storage, pars, cover.double(),
                                      0 if self.kind == 'C70' else 127,
                                      context[:, day] if context is not None else None,
                                      self.core.state_weights.double() if context is not None else None, diagnostics)
            rows.append(torch.stack(row, -1) if diagnostics else row)
        result = torch.stack(rows, 1)
        return (result[..., p.Q_INDEX] if diagnostics else result,
                result if diagnostics else None, (recurrent, storage))


@lru_cache(maxsize=None)
def bounded_day_step(module):
    """原固定参数核隐含soil≤capacity；dPL更新容量时保留水并限制产流可用量。

    只对原核在该隐含前提之外的可用液态水边界作保护，不重置储库，
    不改变合法固定参数轨迹、七公式顺序、拓扑或参数边界。
    """
    import inspect
    tree=ast.parse(inspect.getsource(module.day_step))
    node=next(n for n in ast.walk(tree) if isinstance(n,ast.Assign) and any(isinstance(t,ast.Name) and t.id=='direct' for t in n.targets))
    node.value.body=ast.Call(func=ast.Attribute(value=ast.Name(id='torch',ctx=ast.Load()),attr='minimum',ctx=ast.Load()),
                             args=[node.value.body,ast.Name(id='liquid',ctx=ast.Load())],keywords=[])
    scope=dict(module.__dict__)
    exec(compile(ast.fix_missing_locations(tree),module.__file__,'exec'),scope)
    return scope['day_step']


@lru_cache(maxsize=None)
def bounded_hydro_step(module):
    import inspect
    tree=ast.parse(inspect.getsource(module.six_store_step))
    node=next(n for n in ast.walk(tree) if isinstance(n,ast.Assign) and any(isinstance(t,ast.Name) and t.id=='physical_direct' for t in n.targets))
    node.value=ast.Call(func=ast.Attribute(value=ast.Name(id='torch',ctx=ast.Load()),attr='minimum',ctx=ast.Load()),
                        args=[node.value,ast.Name(id='liquid',ctx=ast.Load())],keywords=[])
    # 仅修改本工程独立加载的命名空间，原代码和原始权重文件保持只读。
    exec(compile(ast.fix_missing_locations(tree),module.__file__,'exec'),module.__dict__)


def trace_columns(model):
    if model.kind == 'HydroMoE':
        return (*[f'F{i}_mixed' for i in range(1,8)],
                *model.assets.pbm.STATE_NAMES, 'et_total', 'storage_change',
                *[f'F{i}_neural_weight' for i in range(1,8)],
                *[f'F{i}_candidate_distance' for i in range(1,8)],
                *[f'F{i}_{branch}' for i in range(1,8) for branch in ('physical','neural')])
    return model.assets.pbm.OUTPUT_NAMES if model.kind != 'LSTM' else ()


class LegacyModel(torch.nn.Module):
    """历史权重保持冻结；旧物理参数以合法源域静态近邻提供，不作目标拟合。"""
    def __init__(self,assets,kind,device):
        super().__init__()
        self.assets=assets;self.kind=kind;self.name='US-Legacy-'+kind
        self.core=assets.make_legacy(kind,device)
        self.parameter_net=None;self.intervention={};self.warm_gate=False
        self.fixed_theta=None

    def encode_static(self, static):
        return static

    def theta(self,static):
        if self.fixed_theta is None: raise ValueError('旧模型必须绑定源域参数')
        return self.fixed_theta.to(static.device)

    def forward(self,x,static,forcing,cover,state=None,diagnostics=False,theta=None):
        theta=self.theta(static) if theta is None else theta
        if self.kind=='HydroMoE': self.core.intervention=self.intervention
        coefficients=torch.cat((theta,cover[:,None].double()),-1)
        return forward(self.kind,self.core,x,static,forcing,coefficients,state,diagnostics)
