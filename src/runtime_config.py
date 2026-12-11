# Copyright 2026 Keqin Xie
# SPDX-License-Identifier: Apache-2.0

"""Unified runtime configuration for the ATSA (Asymmetric Two-Sweep Architecture) stack."""

from __future__ import annotations

import json
import os
from pathlib import Path

_SRC_DIR = Path(__file__).resolve().parent
EXPERIMENT_ROOT = _SRC_DIR.parent
PROJECT_ROOT = (
    EXPERIMENT_ROOT.parents[1]
    if not (EXPERIMENT_ROOT / "models").exists() and (EXPERIMENT_ROOT.parents[1] / "models").exists()
    else EXPERIMENT_ROOT
)
_RUNTIME_FILE = EXPERIMENT_ROOT / "runtime.json"
_RUNTIME = json.loads(_RUNTIME_FILE.read_text(encoding="utf-8")) if _RUNTIME_FILE.is_file() else {}


def _value(name: str, env_suffix: str, default):
    for prefix in ("ATSA_", "TLL_OMNI_"):
        env_key = f"{prefix}{env_suffix}"
        if env_key in os.environ:
            return os.environ[env_key]
    return _RUNTIME.get(name, default)


DATA_ROOT = Path(_value("data_root", "DATA_ROOT", "/data/turing-language-lab/omni-modal"))
PARENT_MANIFEST = Path(_value("parent_manifest", "PARENT_MANIFEST", DATA_ROOT / "parents/parent-manifest.json"))
DONOR_DIR = Path(_value("donor_dir", "DONOR_DIR", PROJECT_ROOT / "models/qwen3.5-0.8b-base"))
WHISPER_DIR = Path(_value("whisper_dir", "WHISPER_DIR", DATA_ROOT / "models/whisper-small"))
MIMI_DIR = Path(_value("mimi_dir", "MIMI_DIR", DATA_ROOT / "models/mimi"))
PARENT_CHECKPOINT = Path(_value("parent_checkpoint", "PARENT_CHECKPOINT", DATA_ROOT / "parents/phase2b-agent-2500"))
TRAIN_DATA = Path(_value("train_data", "TRAIN_DATA", DATA_ROOT / "prepared-v3/phase-2b-32k"))
EVAL_TASKS = Path(_value("eval_tasks", "EVAL_TASKS", DATA_ROOT / "prepared-v3/phase-4-rlvr/eval-tasks-corrected.jsonl"))
EXPERIMENT_OUTPUT_ROOT = Path(_value("experiment_output_root", "EXPERIMENT_OUTPUT_ROOT", DATA_ROOT / "stage2c-moe-upcycle-v1"))
DEVICE = str(_value("device", "DEVICE", "cuda:0"))
CPU_THREADS = int(_value("cpu_threads", "CPU_THREADS", 2))
PREFETCH = int(_value("prefetch", "PREFETCH", 4))
DECODE_WORKERS = int(_value("decode_workers", "DECODE_WORKERS", 4))
MAX_BATCH_TOKENS = int(_value("max_batch_tokens", "MAX_BATCH_TOKENS", 8192))
AUTO_CHUNK_THRESHOLD = int(_value("auto_chunk_threshold", "AUTO_CHUNK_THRESHOLD", 16384))
CE_SHARD_ROWS = int(_value("ce_shard_rows", "CE_SHARD_ROWS", 1024))
SOURCE_CHECKPOINT_GROUP = int(_value("source_checkpoint_group", "SOURCE_CHECKPOINT_GROUP", 4))
SWEEP1_TOKEN_CHUNK = int(_value("sweep1_token_chunk", "SWEEP1_TOKEN_CHUNK", 8192))
MEMORY_SCAN_CHUNK = int(_value("memory_scan_chunk", "MEMORY_SCAN_CHUNK", 16384))
DENSE_TOKEN_LIMIT = int(_value("dense_token_limit", "DENSE_TOKEN_LIMIT", 8192))
VERIFY_MARGIN = float(_value("verify_margin", "VERIFY_MARGIN", 0.0625))
MOE_NUM_EXPERTS = int(_value("moe_num_experts", "MOE_NUM_EXPERTS", 24))
MOE_TOP_K = int(_value("moe_top_k", "MOE_TOP_K", 4))
MOE_EXPERT_DIM = int(_value("moe_expert_dim", "MOE_EXPERT_DIM", 256))
MOE_ROUTE_SCALE = float(_value("moe_route_scale", "MOE_ROUTE_SCALE", 1.0))
MOE_BIAS_LR = float(_value("moe_bias_lr", "MOE_BIAS_LR", 1e-3))
MATMUL_PRECISION = str(_value("matmul_precision", "MATMUL_PRECISION", "highest"))
TF32 = str(_value("tf32", "TF32", "0")).lower() not in {"0", "false", "no"}


def configure_torch(torch_module) -> None:
    """Apply measured-safe global CUDA/CPU knobs."""
    if CPU_THREADS > 0:
        torch_module.set_num_threads(CPU_THREADS)
    torch_module.set_float32_matmul_precision(MATMUL_PRECISION)
    if hasattr(torch_module.backends, "cuda") and hasattr(torch_module.backends.cuda, "matmul"):
        torch_module.backends.cuda.matmul.allow_tf32 = TF32
    if hasattr(torch_module.backends, "cudnn"):
        torch_module.backends.cudnn.allow_tf32 = TF32
    if hasattr(torch_module, "_dynamo") and hasattr(torch_module._dynamo, "config"):
        torch_module._dynamo.config.recompile_limit = max(
            int(getattr(torch_module._dynamo.config, "recompile_limit", 8)), 64
        )
        torch_module._dynamo.config.accumulated_recompile_limit = max(
            int(getattr(torch_module._dynamo.config, "accumulated_recompile_limit", 64)), 256
        )


def require_paths(*paths: Path) -> None:
    missing = [str(path) for path in paths if not path.exists()]
    if missing:
        raise FileNotFoundError("missing configured runtime paths: " + ", ".join(missing))
