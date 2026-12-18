# -*- coding: utf-8 -*-
"""
@File    : engine.py
@Time    : 2026-12-06
@Desc    : 以主模型为 eager 参考，负责 C77 固定形状图捕获、融合物理调用、解析 VJP
           接入与 Windows 扩展构建。所有神经编码及 G1 门控继续使用原 PyTorch 实现。
@Notice  : 扩展在英文构建路径中编译，要求对应 PyTorch、CUDA Toolkit、MSVC 与 SDK。
"""
import argparse
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from functools import lru_cache
from types import FunctionType

import torch

ROOT = Path(__file__).resolve().parent
MODEL_ROOT = ROOT.parent


@lru_cache(maxsize=1)
def engine_settings():
    """只读取外部编译位置和正式验收设置。"""
    path = Path(os.environ.get("HYDROMOE_ACCELERATION_CONFIG", ROOT / "acceleration.local.json")).resolve()
    if not path.is_file():
        raise FileNotFoundError("Set HYDROMOE_ACCELERATION_CONFIG to an external JSON configuration.")
    values = json.loads(path.read_text(encoding="utf-8-sig"))
    required = {"build_root"}
    allowed = required | {"results", "cuda_arch", "max_jobs", "forward_tol", "physical_grad_tol",
                          "neural_grad_tol", "memory_reserve"}
    if not isinstance(values, dict) or required - values.keys() or values.keys() - allowed:
        raise ValueError("Invalid acceleration configuration keys.")
    for key in ("build_root", "results"):
        if key in values:
            values[key] = (path.parent / values[key]).resolve()
            if values[key].is_relative_to(MODEL_ROOT):
                raise ValueError(f"Use a directory outside the repository for {key}.")
    if os.name == "nt" and not str(values["build_root"]).isascii():
        raise ValueError("Windows build_root must use an ASCII path.")
    if "max_jobs" in values and (type(values["max_jobs"]) is not int or values["max_jobs"] < 1):
        raise ValueError("max_jobs must be a positive integer.")
    return values


class BackendUnavailable(RuntimeError):
    pass


def file_sha256(path):
    with Path(path).open('rb') as data:
        return hashlib.file_digest(data,'sha256').hexdigest()


def fingerprint(value):
    return hashlib.sha256(json.dumps(value,sort_keys=True,ensure_ascii=False,
                                     separators=(',',':')).encode('utf-8')).hexdigest()


def runtime_identity(assets):
    """固定实际 Python 路径、物理依赖、构建选项、GPU 与运行精度。"""
    from config import GATE_WARMUP_UPDATES, WARMUP_DAYS, SUPERVISION_DAYS, INFERENCE_CHUNK

    external = [Path(module.__file__) for module in (assets.k,assets.h,assets.pbm,assets.hmodel)]
    external.extend(p for root in (assets.k.ROOT,assets.h.CODE_DIR) for p in root.glob('*.py'))
    settings = engine_settings()
    modules = {'engine':ROOT,'main':MODEL_ROOT}
    missing = {"forward_tol", "physical_grad_tol", "neural_grad_tol", "memory_reserve"} - settings.keys()
    if missing:
        raise BackendUnavailable(f"Production acceptance settings missing: {sorted(missing)}")
    _, flags, arch, _ = _build_spec(False)
    gpu = torch.cuda.get_device_properties(torch.cuda.current_device())
    return dict(
        code={name:{p.name:file_sha256(p) for p in sorted(root.iterdir())
                    if p.is_file() and p.suffix in ('.py','.cpp','.cu')} for name,root in modules.items()},
        external={str(p):file_sha256(p) for p in sorted(set(external))},
        python=str(Path(sys.executable).resolve()),torch=str(torch.__version__),cuda=torch.version.cuda,
        gpu=dict(name=gpu.name,capability=[gpu.major,gpu.minor],total_memory=gpu.total_memory),
        precision={'physical':'FP64','neural':'FP32','tf32_matmul':torch.backends.cuda.matmul.allow_tf32,
                   'tf32_cudnn':torch.backends.cudnn.allow_tf32},
        build=dict(arch='sm_'+arch.replace('.',''),flags=flags,fmad=False),
        scientific=dict(gate=assets.hydro_gate_mode,gate_warmup=GATE_WARMUP_UPDATES,
                        window=[WARMUP_DAYS,SUPERVISION_DAYS],inference_chunk=INFERENCE_CHUNK),
        tolerances=dict(forward=settings["forward_tol"],physical_grad=settings["physical_grad_tol"],
                        neural_grad=settings["neural_grad_tol"],headroom=settings["memory_reserve"]))


def load_production_plan(assets):
    """正式入口只接受单次已签名验收，不自动继承旧证据或切换后端。"""
    from config import EFFECTIVE_BATCH, FULL_MODELS, INFERENCE_BATCH

    results = engine_settings().get("results")
    if results is None:
        raise BackendUnavailable("Set results to the external backend acceptance directory.")
    path = results/'backend_selection.json'
    if not path.is_file():
        raise BackendUnavailable(f'正式 full 缺少验收发布 {path}')
    envelope = json.loads(path.read_text(encoding='utf-8'))
    if envelope['runtime'] != runtime_identity(assets):
        raise BackendUnavailable('正式执行配置与已验收源码、设备或外部核身份不同')
    evidence = (results / envelope['evidence_directory']).resolve()
    if evidence.parent != results or not evidence.is_dir():
        raise BackendUnavailable('正式验收目录无效')
    if envelope['evidence_id']!=fingerprint(envelope['acceptance_identity']):
        raise BackendUnavailable('验收身份签名不符')
    for relative, expected in envelope['artifacts'].items():
        target = (evidence / relative).resolve()
        if not target.is_relative_to(evidence) or file_sha256(target)!=expected:
            raise BackendUnavailable(f'验收证据已改变 {target}')
    for name,expected in envelope['acceptance_identity']['reference_weights'].items():
        if file_sha256(name)!=expected:
            raise BackendUnavailable(f'参考权重身份改变 {name}')
    library = Path(load_compiled(False).__file__)
    if file_sha256(library)!=envelope['binary_sha256']:
        raise BackendUnavailable('已加载 CUDA 扩展与验收二进制不符')
    if set(envelope['models'])!=set(FULL_MODELS):
        raise BackendUnavailable('模型执行计划不完整')
    for name,plan in envelope['models'].items():
        for role in ('training','validation','migration','intervention'):
            row=plan[role]
            if any(row.get(field)!='PASS' for field in ('numerical','performance','memory')):
                raise BackendUnavailable(f'{name} {role} 的执行门禁未通过')
        if (plan['training']['batch']!=EFFECTIVE_BATCH or plan['migration']['batch']>INFERENCE_BATCH
                or plan['validation']['backend'] not in ('eager','fused_forward')):
            raise BackendUnavailable(f'{name} 的执行批量或后端与正式约束不符')
    envelope['file_sha256']=file_sha256(path)
    return envelope


def c77_forward_backward(window, model, batch, stats, segment_days, settings):
    from train import nse_star_log_bias

    q,theta,end,*_=window(model,batch,segment_days)
    loss=nse_star_log_bias(q,batch[-1],stats,settings).sum()/len(q)
    loss.backward()
    gradient=theta.grad.detach()
    gradient.abs().sum(0)
    return loss.detach(),q.detach(),gradient,tuple(v.detach() for v in end[1])


def _graph_window(model, segment_days):
    from train import long_window

    if not segment_days:
        return long_window,False
    if model.kind!='C77' or model.static_encoder.noise or any(
            m.p for m in model.modules() if isinstance(m,torch.nn.Dropout)):
        raise BackendUnavailable('无法确认捕获路径不依赖随机数状态')
    checkpoint=long_window.__globals__['checkpoint']

    def deterministic_checkpoint(function,*args,**kwargs):
        # C77 不含随机算子。关闭捕获不支持的 RNG 保存，保留原分段及重算。
        kwargs['preserve_rng_state']=False
        return checkpoint(function,*args,**kwargs)

    namespace=long_window.__globals__ | {'checkpoint':deterministic_checkpoint}
    return FunctionType(long_window.__code__,namespace,long_window.__name__,long_window.__defaults__),True


class HydroScanEngine:
    """调用真实 eager 物理模型，后端失败时仅在显式允许时回退。"""

    def __init__(self, model, backend='eager', *, allow_eager=False, block_size=None, fmad=False, layout=0):
        if backend not in ('eager', 'cuda_graph', 'fused_forward', 'fused_autograd'):
            raise ValueError(backend)
        self.model, self.eager_forward = model, getattr(model,'_eager_forward',model.forward)
        self.requested_backend = backend
        self.backend, self.block_size, self.layout = backend, block_size, layout
        self.api = None
        self.graph = None
        if backend in ('fused_forward','fused_autograd'):
            if block_size is None:
                raise ValueError("Provide the accepted block_size for a fused backend.")
            try:
                self.api = load_compiled(fmad)
                if not hasattr(self.api, 'scan_forward') or (backend=='fused_autograd' and not hasattr(self.api, 'scan_backward')):
                    raise BackendUnavailable(f'{model.name} 的 {backend} 尚无已编译算子')
            except BackendUnavailable:
                if not allow_eager:
                    raise
                self.backend = 'eager'
        elif backend=='cuda_graph' and self.model.kind!='C77':
            if not allow_eager:
                raise BackendUnavailable('训练 CUDA Graph 仅支持已验收的 C77 模型')
            self.backend = 'eager'

    def capture_training(self, example, optimizer, settings, segment_days, *, warm_steps=2):
        """固定训练形状捕获。梯度裁剪、AdamW 和 scheduler 仍由调用方执行。"""
        if self.backend!='cuda_graph' or not self.model.training:
            raise BackendUnavailable('需要 C77 训练态 CUDA Graph 后端')
        batch,stats=example
        from config import EFFECTIVE_BATCH, SUPERVISION_DAYS, WARMUP_DAYS
        if (batch[0].shape[:2] != (EFFECTIVE_BATCH, WARMUP_DAYS + SUPERVISION_DAYS)
                or batch[-1].shape != (EFFECTIVE_BATCH, SUPERVISION_DAYS)):
            raise ValueError('CUDA Graph training shape differs from the external run configuration.')
        device=next(self.model.parameters()).device
        window,adapted=_graph_window(self.model,segment_days)
        self.graph_inputs=tuple(t.to(device,non_blocking=True) for t in batch),stats.to(device,non_blocking=True)
        caller=torch.cuda.current_stream(device)
        side=torch.cuda.Stream(device=device)
        side.wait_stream(caller)
        with torch.cuda.stream(side):
            for _ in range(warm_steps):
                optimizer.zero_grad(set_to_none=True)
                c77_forward_backward(window,self.model,*self.graph_inputs,segment_days,settings)
        caller.wait_stream(side)
        optimizer.zero_grad(set_to_none=True)
        self.graph=torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.graph,stream=side):
            self.graph_outputs=c77_forward_backward(window,self.model,*self.graph_inputs,segment_days,settings)
        return adapted

    def replay_training(self, example):
        """复制下一训练窗并回放。返回张量在下次回放前使用。"""
        if self.graph is None:
            raise BackendUnavailable('C77 CUDA Graph 尚未捕获')
        batch,stats=example
        stored,stats_buffer=self.graph_inputs
        for destination,source in zip((*stored,stats_buffer),(*batch,stats),strict=True):
            if destination.shape!=source.shape or destination.dtype!=source.dtype:
                raise ValueError('CUDA Graph 换窗形状或 dtype 不符')
            destination.copy_(source,non_blocking=True)
        self.graph.replay()
        return self.graph_outputs

    def __call__(self, x, static, forcing, cover, state=None, diagnostics=False, theta=None, capture_candidates=True):
        if self.backend == 'eager':
            return self.eager_forward(x,static,forcing,cover,state,diagnostics,theta,capture_candidates)
        if self.backend=='cuda_graph':
            raise BackendUnavailable('训练 CUDA Graph 使用 capture_training / replay_training')
        kind = {'C77':0,'C70':1,'HydroMoE':2}.get(self.model.kind)
        if kind is None or (kind==2 and self.model.core.gate_mode!='G1'):
            raise BackendUnavailable('融合算子只支持正式 C77、C70 及 G1 HydroMoE')
        if theta is None:
            raise ValueError('融合算子需要与 eager 一致的显式物理参数')
        empty = forcing.new_empty(0,dtype=torch.float64)
        context = weights = gate = empty
        if kind==2:
            core = self.model.core
            recurrent, storage = (None,None) if state is None else (state[:2],state[2:])
            context, recurrent = core.encoder(x,static,recurrent)
            encoded = core.expert_input(torch.cat((context,x),dim=-1))
            context = core.flux_heads(core.expert_dropout(encoded)).double()
            weights = core.state_weights.double()
            gate = core.gate.weights(core.gate.project(encoded)).double()
        else:
            recurrent, storage = (None,None) if state is None else state
            if kind==1:
                core = self.model.core
                features = torch.cat((x,static[:,None].expand(-1,x.shape[1],-1)),-1)
                hidden,recurrent = core.encoder(features,recurrent)
                context = core.head(torch.cat((hidden,x),-1)).double()
                weights = core.state_weights.double()
                if self.backend=='fused_autograd' and torch.is_grad_enabled() and core.state_weights.requires_grad:
                    # C70 eager 对共享 FP32 参数每日独立转换，保留逐日规约和回写舍入。
                    weights = torch.stack((weights, *(core.state_weights.double() for _ in range(x.shape[1]-1))))
        initial = theta.new_zeros((len(theta),6)) if storage is None else torch.stack(tuple(storage),-1)
        diag = (2 if kind==2 and capture_candidates else 1) if diagnostics else 0
        inputs = tuple(t.double().contiguous() for t in (forcing,theta,cover,initial,context,weights,gate))
        if self.backend=='fused_autograd' and torch.is_grad_enabled() and any(t.requires_grad for t in inputs):
            q, final, trace = _Scan.apply(self.api,kind,diag,self.block_size,self.layout,*inputs)
        else:
            if torch.is_grad_enabled() and any(t.requires_grad for t in inputs):
                raise BackendUnavailable('融合前向须在推理态调用')
            q,final,trace,_ = self.api.scan_forward(*inputs,kind,diag,self.block_size,self.layout,False)
        stores = final.unbind(-1)
        carry = (*recurrent,*stores) if kind==2 else (recurrent,stores)
        return q,trace if diagnostics else None,carry


class _Scan(torch.autograd.Function):
    @staticmethod
    def forward(ctx, api, kind, diag, block_size, layout, *inputs):
        if diag:
            raise BackendUnavailable('融合反向当前仅支持正式无诊断训练')
        sent = (*inputs[:5],inputs[5][0],inputs[6]) if inputs[5].ndim==3 else inputs
        q, final, trace, trajectory = api.scan_forward(*sent,kind,diag,block_size,layout,True)
        ctx.api,ctx.kind,ctx.block_size,ctx.layout = api,kind,block_size,layout
        ctx.save_for_backward(*inputs,trajectory)
        return q,final,trace

    @staticmethod
    def backward(ctx, gq, gfinal, _gtrace):
        grads = ctx.api.scan_backward(*ctx.saved_tensors,gq.contiguous(),gfinal.contiguous(),
                                      ctx.kind,ctx.block_size,ctx.layout)
        return (None,None,None,None,None,*grads)


def _command(args, **kwargs):
    print(subprocess.list2cmdline(list(map(str, args))), flush=True)
    return subprocess.run(list(map(str, args)), **kwargs)


def _compiler_environment():
    scripts = Path(sys.executable).parent / 'Scripts'
    if scripts.is_dir():
        os.environ['PATH'] = str(scripts) + os.pathsep + os.environ['PATH']
    if shutil.which('cl.exe'):
        return True
    installer = Path(os.environ.get('ProgramFiles(x86)', 'C:/Program Files (x86)'))
    vswhere = installer / 'Microsoft Visual Studio/Installer/vswhere.exe'
    if not vswhere.is_file():
        return False
    args = [vswhere, '-all', '-products', '*', '-property', 'installationPath']
    result = _command(args, check=True, capture_output=True, text=True, errors='replace')
    print(result.stdout, flush=True)
    for root in result.stdout.splitlines():
        vcvars = Path(root.strip()) / 'VC/Auxiliary/Build/vcvars64.bat'
        print(f'VCVAR64 {vcvars}: {vcvars.is_file()}', flush=True)
        if not vcvars.is_file():
            continue
        command = f'cmd.exe /d /s /c ""{vcvars}" && set"'
        print(command, flush=True)
        result = subprocess.run(command, capture_output=True, text=True, errors='replace',
                                env=os.environ | {'VSLANG': '1033'})
        if result.returncode:
            print(result.stdout, result.stderr, flush=True)
            continue
        for line in result.stdout.splitlines():
            if '=' in line and not line.startswith('='):
                key, value = line.split('=', 1)
                os.environ[key] = value
        if shutil.which('cl.exe'):
            os.environ['DISTUTILS_USE_SDK'] = '1'
            return True
    return False


def _stage(sources, signature):
    folder = engine_settings()["build_root"] / signature
    folder.mkdir(parents=True, exist_ok=True)
    for source in sources:
        shutil.copyfile(source, folder / source.name)
    return folder


def build_python():
    """Windows 上为含非 ASCII 字符的 Python 环境创建构建目录内的联接。"""
    real = Path(sys.prefix).resolve()
    if os.name != "nt" or str(real).isascii():
        return Path(sys.executable)
    root = engine_settings()["build_root"]
    root.mkdir(parents=True, exist_ok=True)
    key = hashlib.sha256(os.fsencode(real)).hexdigest()[:10]
    alias = root / f'torch_env_{key}'
    if not alias.exists():
        env = os.environ | {'HYDRO_ASCII_PREFIX':str(alias), 'HYDRO_REAL_PREFIX':str(real)}
        _command(['powershell.exe','-NoProfile','-NonInteractive','-Command',
                  'New-Item -Path $env:HYDRO_ASCII_PREFIX -ItemType Junction -Target $env:HYDRO_REAL_PREFIX'],
                 env=env, check=True, capture_output=True)
    executable = alias / Path(sys.executable).name
    if alias.resolve() != real or not executable.is_file():
        raise BackendUnavailable('The build-directory Python alias points to the wrong environment.')
    return executable


def _build_spec(fmad):
    from torch.utils import cpp_extension

    CUDA_HOME = cpp_extension.CUDA_HOME
    flags = ['--ptxas-options=-v'] if fmad else ['--ptxas-options=-v','--fmad=false']
    arch = engine_settings().get("cuda_arch")
    if arch is None:
        if not torch.cuda.is_available():
            raise BackendUnavailable("An active CUDA device or external cuda_arch is required.")
        arch = '.'.join(map(str, torch.cuda.get_device_capability()))
    if not isinstance(arch, str) or len(arch.split('.')) != 2 or not all(p.isdigit() for p in arch.split('.')):
        raise ValueError("cuda_arch must use major.minor notation.")
    paths = [ROOT / file for file in ('hydro_bindings.cpp', 'hydro_kernels.cu')]
    identity = (flags, arch, torch.__version__, CUDA_HOME, sys.implementation.cache_tag, sys.platform)
    key = hashlib.sha256(b''.join(p.read_bytes() for p in paths) + repr(identity).encode()).hexdigest()[:20]
    return key, flags, arch, paths


@lru_cache(maxsize=2)
def load_compiled(fmad=False):
    key, _, _, _ = _build_spec(fmad)
    name = 'hydroscan_' + key
    suffix = '.pyd' if os.name == 'nt' else '.so'
    binary = engine_settings()["build_root"] / key / (name + suffix)
    if binary.is_file():
        spec = importlib.util.spec_from_file_location(name,binary)
        if spec is not None and spec.loader is not None:
            module = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(module)
            return module
    raise BackendUnavailable(f'找不到对应源码与 FMA 参数的扩展 {name}')


def _build_module(fmad):
    from torch.utils import cpp_extension

    CUDA_HOME = cpp_extension.CUDA_HOME
    cpp_extension.SUBPROCESS_DECODE_ARGS = ('utf-8', 'replace')
    key, flags, arch, paths = _build_spec(fmad)
    folder = _stage(paths, key)
    os.environ['TORCH_CUDA_ARCH_LIST'] = arch
    jobs = engine_settings().get("max_jobs")
    if jobs is not None:
        os.environ["MAX_JOBS"] = str(jobs)
    if not CUDA_HOME:
        raise BackendUnavailable("Set CUDA_HOME or CUDA_PATH to a toolkit with nvcc.")
    nvcc = Path(CUDA_HOME) / ('bin/nvcc.exe' if os.name == 'nt' else 'bin/nvcc')
    if not nvcc.is_file():
        raise BackendUnavailable(f"CUDA compiler missing: {nvcc}")
    _command([nvcc, '--version'], check=True)
    if os.name == 'nt' and not _compiler_environment():
        raise BackendUnavailable("A Visual Studio x64 C++ toolchain and Windows SDK are required.")
    api = cpp_extension.load(name='hydroscan_' + key, sources=[str(folder/p.name) for p in paths],
                             build_directory=str(folder), with_cuda=True, extra_cuda_cflags=flags, verbose=True)
    binary = Path(api.__file__)
    with binary.open('rb') as handle:
        checksum = hashlib.file_digest(handle,'sha256').hexdigest()
    return api,dict(build=str(folder), binary=str(binary), binary_sha256=checksum, flags=flags, arch='sm_'+arch.replace('.',''))


def e0_worker(fmad=False, smoke_only=True):
    """在子进程收集完整编译输出，失败保留原始 nvcc 与 MSVC 诊断。"""
    api, meta = _build_module(fmad)

    class Square(torch.autograd.Function):
        @staticmethod
        def forward(ctx, x):
            ctx.save_for_backward(x)
            return api.square(x)

        @staticmethod
        def backward(ctx, grad):
            return api.square(ctx.saved_tensors[0], grad.contiguous())

    if smoke_only:
        for stream in (torch.cuda.current_stream(), torch.cuda.Stream()):
            with torch.cuda.stream(stream):
                x = torch.linspace(-2, 3, 10001, device='cuda', dtype=torch.float64).requires_grad_()
                upstream = torch.linspace(.1, .9, x.numel(), device=x.device, dtype=x.dtype)
                y = Square.apply(x)
                dx, = torch.autograd.grad(y, x, upstream)
                torch.testing.assert_close(y, x.square(), atol=0, rtol=0)
                torch.testing.assert_close(dx, 2*x*upstream, atol=0, rtol=0)
        meta.update(fp64_forward=True, fp64_backward=True, nondefault_stream=True)
    meta.update(scan_forward=hasattr(api,'scan_forward'),scan_backward=hasattr(api,'scan_backward'))
    print(json.dumps(meta | {'status':'PASS'}), flush=True)


def compile_e0(log, *, fmad=False, smoke_only=True):
    env = os.environ | {'PYTHONIOENCODING': 'utf-8'}
    with log.open('w', encoding='utf-8') as stream:
        args = [str(build_python()), '-B', '-c',
                f'from engine import e0_worker; e0_worker(fmad={fmad!r}, smoke_only={smoke_only!r})']
        stream.write(subprocess.list2cmdline(args) + '\n')
        stream.flush()
        result = subprocess.run(args, cwd=ROOT, env=env, stdout=stream, stderr=subprocess.STDOUT)
    if result.returncode:
        evidence = log.read_text(encoding='utf-8', errors='replace')
        status = 'BLOCKED' if 'BackendUnavailable' in evidence else 'FAIL'
        return dict(status=status, exit_code=result.returncode, log=log.name)
    return json.loads(log.read_text(encoding='utf-8').splitlines()[-1]) | {'log': log.name}



def main():
    parser = argparse.ArgumentParser(description="Build or verify the HydroMoE CUDA extension.")
    operation = parser.add_mutually_exclusive_group(required=True)
    operation.add_argument("--build", action="store_true", help="Compile and run the FP64 CUDA smoke test.")
    operation.add_argument("--check-compiled", action="store_true", help="Load the matching extension from the configured build directory.")
    parser.add_argument("--fmad", action="store_true", help="Build the alternate FMA variant for comparison.")
    args = parser.parse_args()
    if args.check_compiled:
        api = load_compiled(args.fmad)
        print(json.dumps({"status": "OK", "sha256":file_sha256(api.__file__),
                          "forward":hasattr(api, "scan_forward"), "backward":hasattr(api, "scan_backward")}))
        return
    root = engine_settings()["build_root"]
    root.mkdir(parents=True, exist_ok=True)
    log = root / ('build_fma.log' if args.fmad else 'build.log')
    result = compile_e0(log, fmad=args.fmad)
    print(json.dumps(result))
    if result["status"] != "PASS":
        raise SystemExit(f"CUDA build or smoke test failed. See {log}.")


if __name__ == "__main__":
    main()
