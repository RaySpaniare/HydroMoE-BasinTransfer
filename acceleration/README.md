# CUDA acceleration

This directory contains the native CUDA kernels (`hydro_kernels.cu`), their PyTorch C++ binding (`hydro_bindings.cpp`), and the Python dispatch and build driver (`engine.py`). The fused scan supports C77, C70, and G1 HydroMoE. Physical tensors use FP64. The engine also supports the existing eager path and fixed-shape C77 CUDA Graph replay.

## Build and smoke test

Use a CUDA-enabled PyTorch environment, a compatible CUDA toolkit with `nvcc`, and Ninja. On Windows, install the MSVC x64 C++ toolchain and Windows SDK. A build directory outside this checkout is required. Use an ASCII path on Windows. The code detects the current CUDA device's architecture unless an external configuration specifies it.

Set `HYDROMOE_ACCELERATION_CONFIG` to a local JSON file. At compile time only `build_root` is required.

| Field | Purpose |
| --- | --- |
| `build_root` | External directory for compilation logs, staged sources, cached binaries and the temporary Python alias used on Windows |
| `cuda_arch` | Optional target compute capability in major.minor notation |
| `max_jobs` | Optional parallel build-job limit |
| `results` | External backend acceptance directory required for full-mode execution |
| `forward_tol`, `physical_grad_tol`, `neural_grad_tol`, `memory_reserve` | External tolerance and memory headroom settings used by the production acceptance identity |

Relative paths are resolved from the external JSON's directory.

```powershell
python -m pip install -r requirements.txt
$env:HYDROMOE_ACCELERATION_CONFIG = (Resolve-Path /path/to/acceleration.local.json).Path
python acceleration/engine.py --build
python acceleration/engine.py --check-compiled
```

The build command compiles the extension with FMA contraction disabled, then checks FP64 forward and backward operations on the default and a non-default CUDA stream. It writes the compiler log to the external build directory. `--build --fmad` builds a separately keyed variant for comparison. `--check-compiled --fmad` loads that variant. Only the default no-FMA binary is bound by the standard production acceptance check.

## Connect to basin transfer

Use the external transfer configuration described in the [project README](../README.md). Full mode uses this directory by default. Keep the numerical and performance acceptance for the exact checkout, Python/PyTorch/CUDA stack, GPU, external physical dependencies and compiled binary in the external `results` directory. The compile smoke test does not generate production acceptance.

The acceptance workflow must supply `backend_selection.json`, its evidence directory and the referenced evidence files. The engine checks the runtime identity, binary digest, evidence digests, reference weight digests, and acceptance status for training, validation, migration, and interventions. Existing certificates from another checkout must be regenerated against the bundled sources. The local acceptance workflow can obtain the expected identity with `acceleration.engine.runtime_identity(assets)` using the same transfer assets and disabled TF32 settings as the main entry point.

```powershell
$env:HYDROMOE_TRANSFER_CONFIG = (Resolve-Path /path/to/transfer.local.json).Path
python main.py --check-config
python main.py --check-backend
python main.py
```

Datasets, fitted parameters, weights, acceptance artifacts, compiled extensions and build logs are kept outside the repository. Block size, layout, batch size and backend selection come from the external accepted plan.
