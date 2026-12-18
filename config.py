"""External settings for source-domain training and zero-shot basin transfer."""
from datetime import date
from functools import lru_cache
import json
import math
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent
FULL_MODELS = (
    "Global-dPL-C77", "Global-LSTM", "Global-dPL-C70", "Global-dPL-HydroMoE", "US-dPL-HydroMoE",
)
FOLDERS = (
    '00_数据与空间审计', '01_GPU性能与数值验收', '02_Global_LSTM',
    '03_Global_dPL_C77', '04_Global_dPL_C70', '05_Global_dPL_HydroMoE',
    '06_US_dPL_HydroMoE', '07_全球零样本迁移', '08_七过程反事实干预',
    '09_时间外推', '10_中国独立验证', '11_综合统计与审计',
)
PATHS = (
    "KNOWLEDGE", "HYDRO", "SOURCE", "GLOBAL", "US", "CHINA", "CHINA_AUDIT", "DATA_MANIFEST",
    "TARGET_MANIFEST", "TARGET_WINDOWS", "SPATIAL", "STATIONS", "SPATIAL_ALGORITHM_SOURCE",
    "RESULT", "HISTORICAL_DEVELOPMENT", "DEVELOPMENT_SPLIT", "RAW", "RAW_ALTERNATE",
    "HYSETS_BOUNDARY_REFERENCE",
)
FULL_PATHS = ("APPROVED_DEVELOPMENT",)
OPTIONAL_PATHS = ("ENGINE_ROOT",)
WINDOWS = ("COMMON_HISTORY", "PRIMARY", "SECOND", "TRAIN", "VALIDATION")
COUNTS = (
    "WARMUP_DAYS", "US_COUNT", "FIVE_COUNT", "FULL_SOURCE_COUNT", "CACHE_WINDOWS", "CPU_WORKERS",
    "SEED", "MAX_UPDATES", "VALIDATE_EVERY", "CHECKPOINT_EVERY", "WARMUP_UPDATES",
    "MIN_EARLY_STOP_UPDATES", "EARLY_STOP_VALIDATIONS", "SUPERVISION_DAYS",
    "EFFECTIVE_BATCH", "EFFECTIVE_BATCH_FALLBACK", "CHECKPOINT_DAYS", "PLE_BINS", "STATIC_DIM",
    "SWAD_CONVERGE", "SWAD_TOLERANCE", "GATE_WARMUP_UPDATES", "INFERENCE_CHUNK", "INFERENCE_BATCH",
    "VALIDATION_BATCH", "C77_VALIDATION_BATCH", "LSTM_REPLAY_BATCH", "REPRESENTATIVE_COUNT",
)
NUMBERS = (
    "MIN_LEARNING_RATE", "C77_PEAK_LEARNING_RATE", "C77_FALLBACK_LEARNING_RATE",
    "STATIC_NOISE", "STATIC_DROPOUT", "SWAD_RATIO", "BALANCE_DAILY_MM",
    "BALANCE_CUMULATIVE_MM", "BOUNDARY_FRACTION", "PARAMETER_HEAD_INIT_STD", "SWAD_TEMPORAL_TOLERANCE",
)
OPTIONS = (
    "RUN_MODE", "HYDROMOE_GATE_MODE", "TARGET_DATA_START", "SOURCE_ZERO_FRACTION_EXEMPTIONS",
    "FULL_SELECTION_STEPS", "USE_SWAD", "USE_CMA_TEACHER", "PROTOCOL", "CUDA_SEARCH_BATCHES",
    "DEVELOPMENT_SPLIT_SHA256", "HYSETS_CRS_REFERENCE", "HYSETS_REFERENCE_DROPBOX_HASH",
    "PARAMETER_HEAD_WIDTHS",
)
FULL_OPTIONS = ("APPROVED_LOCK_SHA256",)


@lru_cache(maxsize=1)
def settings():
    """Load the external run configuration without bundling its values."""
    path = Path(os.getenv("HYDROMOE_TRANSFER_CONFIG", ROOT / "transfer.local.json")).resolve()
    if not path.is_file():
        raise FileNotFoundError("Set HYDROMOE_TRANSFER_CONFIG to an external JSON configuration file.")
    values = json.loads(path.read_text(encoding="utf-8-sig"))
    if not isinstance(values, dict) or values.get("RUN_MODE") not in ("development", "full"):
        raise ValueError("The external JSON must set RUN_MODE to development or full.")
    required = set((*PATHS, *WINDOWS, *COUNTS, *NUMBERS, *OPTIONS))
    full = values["RUN_MODE"] == "full"
    if full:
        required.update((*FULL_PATHS, *FULL_OPTIONS))
    missing = sorted(required - values.keys())
    unknown = sorted(values.keys() - required - set((*FULL_PATHS, *FULL_OPTIONS, *OPTIONAL_PATHS)))
    if missing or unknown:
        raise ValueError(f"External configuration fields missing={missing}, unknown={unknown}")
    for key in (*PATHS, *FULL_PATHS, *OPTIONAL_PATHS):
        if key in values:
            values[key] = (path.parent / values[key]).resolve()
    values.setdefault("ENGINE_ROOT", ROOT / "acceleration")
    for key in WINDOWS:
        first, last = values[key]
        if date.fromisoformat(first) > date.fromisoformat(last):
            raise ValueError(f"{key}: window start must not follow its end")
        values[key] = tuple(values[key])
    date.fromisoformat(values["TARGET_DATA_START"])
    allow_zero = {"SEED", "WARMUP_UPDATES", "GATE_WARMUP_UPDATES", "MIN_EARLY_STOP_UPDATES"}
    if any(type(values[key]) is not int or values[key] < (0 if key in allow_zero else 1) for key in COUNTS):
        raise ValueError("Invalid integer or count in the external configuration")
    if any(type(values[key]) not in (int, float) or not math.isfinite(values[key]) or values[key] < 0
           for key in NUMBERS):
        raise ValueError("Numeric settings must be finite and nonnegative")
    if not 0 <= values["STATIC_DROPOUT"] < 1 or values["WARMUP_UPDATES"] >= values["MAX_UPDATES"]:
        raise ValueError("Invalid dropout or optimizer warm-up budget")
    if type(values["USE_SWAD"]) is not bool or values["USE_CMA_TEACHER"] is not False:
        raise ValueError("Provide a boolean USE_SWAD and disable USE_CMA_TEACHER.")
    steps = values["FULL_SELECTION_STEPS"]
    if set(steps) != set(FULL_MODELS[:2]) or any(
        type(value) is not int or not 0 < value <= values["MAX_UPDATES"] for value in steps.values()
    ):
        raise ValueError("FULL_SELECTION_STEPS must give a valid selection step for C77 and LSTM.")
    widths = values["PARAMETER_HEAD_WIDTHS"]
    if len(widths) != 2 or any(type(value) is not int or value < 1 for value in widths):
        raise ValueError("PARAMETER_HEAD_WIDTHS must contain the two positive hidden widths.")
    batches = values["CUDA_SEARCH_BATCHES"]
    if not batches or any(type(value) is not int or value < 1 for value in batches):
        raise ValueError("CUDA_SEARCH_BATCHES must contain positive batch sizes.")
    values["MODELS"] = FULL_MODELS if full else FULL_MODELS[:2]
    return values


@lru_cache(maxsize=None)
def read_manifest(name):
    return json.loads(settings()[name].read_text(encoding="utf-8-sig"))


def __getattr__(name):
    if name == "DATA_SELECTION":
        return read_manifest("DATA_MANIFEST")
    if name == "TARGET":
        manifest = settings()["TARGET_MANIFEST"]
        return (manifest.parent / read_manifest("TARGET_MANIFEST")["file"]).resolve()
    if name == "QUALITY_CSV":
        manifest = settings()["DATA_MANIFEST"]
        return (manifest.parent / read_manifest("DATA_MANIFEST")["quality_file"]).resolve()
    if name in (*PATHS, *FULL_PATHS, *OPTIONAL_PATHS, *WINDOWS, *COUNTS, *NUMBERS, *OPTIONS, *FULL_OPTIONS, "MODELS"):
        return settings()[name]
    raise AttributeError(name)


def check_inputs():
    """Validate the configured assets without starting training or opening checkpoints."""
    values = settings()
    required = ["SOURCE", "DATA_MANIFEST", "TARGET_MANIFEST", "TARGET_WINDOWS",
                "SPATIAL", "STATIONS", "DEVELOPMENT_SPLIT", "SPATIAL_ALGORITHM_SOURCE"]
    if values["RUN_MODE"] == "full":
        required.append("GLOBAL")
    missing = [key for key in required if not values[key].is_file()]
    for key in ("KNOWLEDGE", "HYDRO"):
        if not (values[key] / "代码" / "config.py").is_file():
            missing.append(key + "/代码/config.py")
    if values["RUN_MODE"] == "full":
        if not (values["ENGINE_ROOT"] / "engine.py").is_file():
            missing.append("ENGINE_ROOT/engine.py")
        if not (values["APPROVED_DEVELOPMENT"] / "development_lock.json").is_file():
            missing.append("APPROVED_DEVELOPMENT/development_lock.json")
    if missing:
        raise FileNotFoundError("Missing external inputs: " + ", ".join(missing))
    if not __getattr__("QUALITY_CSV").is_file():
        raise FileNotFoundError("quality_file from DATA_MANIFEST")
    if values["RUN_MODE"] == "full" and not __getattr__("TARGET").is_file():
        raise FileNotFoundError("file from TARGET_MANIFEST")
    return values["RUN_MODE"]
