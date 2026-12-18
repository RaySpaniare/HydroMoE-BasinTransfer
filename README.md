# HydroMoE Basin Transfer

**Zero-shot transfer to unseen river basins**

This independent repository contains the cross-basin transfer stage of the HydroMoE research series. It compares global and US-trained HydroMoE with the regional LSTM, C70 and C77 references. The pipeline covers source-domain training and model selection, frozen target-basin inference, temporal extrapolation and paired hydrological process interventions.

## Setup

Use Python 3.11 or a compatible newer environment with a CUDA-enabled PyTorch installation. Install the dependencies and point the runner at an external JSON file:

```powershell
python -m pip install -r requirements.txt
$env:HYDROMOE_TRANSFER_CONFIG = (Resolve-Path /path/to/transfer.local.json).Path
python main.py --check-config
python main.py --check-assets
python main.py
```

`--check-config` checks the configuration and required paths without opening weights. `--check-assets` checks historical file identities, basin cohorts, scaling and checkpoints on CPU. The regular entry point uses CUDA for training and replay. Run `development` to produce a source-domain development lock. Run `full` with an approved development lock and compatible engine to train the configured models, freeze their selection and evaluate target basins. Use independent output directories for different protocols.

## External inputs

All paths are relative to the JSON file unless absolute. The repository does not include observations, forcing data, selected station IDs, fitted parameters, trained weights or an effective experiment configuration.

| Fields | What to supply |
| --- | --- |
| `KNOWLEDGE`, `HYDRO` | Roots of the compatible knowledge-poisoning and HydroMoE 1.1 research runs. Each has its model code in `代码/` with its corresponding config and archived run outputs. The pipeline checks cohort IDs, calibration provenance, scaling and weights. The public source snapshots alone do not contain these artifacts. |
| `SOURCE`, `GLOBAL`, `US`, `CHINA`, `CHINA_AUDIT` | Source and global forcing tables, historical US input reference, and optional independent Chinese validation table and audit. The US reference is recorded as provenance; it is not a substitute for `SOURCE`. |
| `DATA_MANIFEST`, `TARGET_MANIFEST` | Source and target JSON manifests. The source manifest's `quality_file` and target manifest's `file` resolve relative to their own manifest directories. Keep the original selection checksums in these manifests. |
| `TARGET_WINDOWS`, `SPATIAL`, `STATIONS`, `SPATIAL_ALGORITHM_SOURCE` | Target evaluation windows, spatial exclusion audit, station metadata and the trusted source of the spatial and runoff quality rules. |
| `RAW`, `RAW_ALTERNATE`, `HYSETS_BOUNDARY_REFERENCE`, `HYSETS_CRS_REFERENCE`, `HYSETS_REFERENCE_DROPBOX_HASH` | Boundary archives, their CRS reference and checksum. They support spatial auditing. |
| `RESULT`, `HISTORICAL_DEVELOPMENT`, `DEVELOPMENT_SPLIT`, `DEVELOPMENT_SPLIT_SHA256` | Output directory, optional historical replay directory, and source development split with its checksum. |
| `APPROVED_DEVELOPMENT`, `APPROVED_LOCK_SHA256`, `ENGINE_ROOT` | Required in full mode. An approved development run directory containing its lock and identity files, the lock digest, and the external CUDA backend directory containing `engine.py`, its build sources, and the approved backend plan. |

The historical model and spatial audit loaders execute supplied Python source. Point them at trusted, compatible research code with its matching archives. The external CUDA backend is required for full mode. Point the backend's configured model root at this checkout, then regenerate its accepted backend plan for these source files and the intended GPU and runtime. Generate the development lock with this checkout as well. The full-mode runner verifies both identities before starting training. This repository contains the experiment driver and does not redistribute the separate engine or its build artifacts.

### Run settings

| Group | External keys |
| --- | --- |
| Protocol | `RUN_MODE`, `PROTOCOL`, `HYDROMOE_GATE_MODE`, `SEED`, `COMMON_HISTORY`, `TRAIN`, `VALIDATION`, `PRIMARY`, `SECOND`, `TARGET_DATA_START`, `WARMUP_DAYS` |
| Cohorts and audit | `US_COUNT`, `FIVE_COUNT`, `FULL_SOURCE_COUNT`, `SOURCE_ZERO_FRACTION_EXEMPTIONS`, `REPRESENTATIVE_COUNT`, `BALANCE_DAILY_MM`, `BALANCE_CUMULATIVE_MM`, `BOUNDARY_FRACTION` |
| Model | `PLE_BINS`, `STATIC_DIM`, `STATIC_NOISE`, `STATIC_DROPOUT`, `PARAMETER_HEAD_WIDTHS`, `PARAMETER_HEAD_INIT_STD`, `GATE_WARMUP_UPDATES`, `USE_CMA_TEACHER` |
| Optimization and selection | `FULL_SELECTION_STEPS`, `USE_SWAD`, `MAX_UPDATES`, `WARMUP_UPDATES`, `MIN_EARLY_STOP_UPDATES`, `EARLY_STOP_VALIDATIONS`, `VALIDATE_EVERY`, `CHECKPOINT_EVERY`, `MIN_LEARNING_RATE`, `C77_PEAK_LEARNING_RATE`, `C77_FALLBACK_LEARNING_RATE`, `SWAD_CONVERGE`, `SWAD_TOLERANCE`, `SWAD_RATIO`, `SWAD_TEMPORAL_TOLERANCE` |
| Compute and replay | `CPU_WORKERS`, `CACHE_WINDOWS`, `SUPERVISION_DAYS`, `EFFECTIVE_BATCH`, `EFFECTIVE_BATCH_FALLBACK`, `CHECKPOINT_DAYS`, `INFERENCE_CHUNK`, `INFERENCE_BATCH`, `VALIDATION_BATCH`, `C77_VALIDATION_BATCH`, `LSTM_REPLAY_BATCH`, `CUDA_SEARCH_BATCHES` |

Dates use ISO format. Each period is a start/end pair. `FULL_SELECTION_STEPS` maps `Global-dPL-C77` and `Global-LSTM` to their approved update steps. `PARAMETER_HEAD_WIDTHS` contains the two hidden widths in order. `CUDA_SEARCH_BATCHES` is a list of candidate batch sizes. The transfer protocol requires `USE_CMA_TEACHER` to be false. Keep the actual values in the external JSON.
