# Copyright 2026 Keqin Xie
# SPDX-License-Identifier: Apache-2.0

"""Unified runtime configuration for the ATSA (Asymmetric Two-Sweep Architecture) stack."""

from __future__ import annotations

import json
import os
from pathlib import Path
import shutil
import tempfile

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


def _resolve_shm_root() -> str | None:
    override = _value("shm_tmp_root", "SHM_TMP_ROOT", "")
    if override:
        p = Path(str(override))
        return str(p) if p.is_dir() and os.access(p, os.W_OK) else None
    shm = Path("/dev/shm")
    if shm.is_dir() and os.access(shm, os.W_OK):
        return str(shm)
    return tempfile.gettempdir()


def _resolve_lean_bin() -> Path:
    env_bin = _value("lean_bin", "LEAN_BIN", "")
    if env_bin:
        return Path(str(env_bin))
    home = Path.home()
    elan_toolchains = home / ".elan" / "toolchains"
    if elan_toolchains.is_dir():
        # Compiled Mathlib modules require the exact Lean toolchain used by Lake.
        toolchain_file = MATHLIB_DIR / "lean-toolchain"
        if toolchain_file.is_file():
            toolchain = toolchain_file.read_text(encoding="utf-8").strip()
            pinned = elan_toolchains / toolchain.replace("/", "--").replace(":", "---") / "bin" / "lean"
            if pinned.is_file():
                return pinned
        for tc in sorted(elan_toolchains.iterdir(), reverse=True):
            cand = tc / "bin" / "lean"
            if cand.is_file():
                return cand
    found = shutil.which("lean")
    if found:
        return Path(found)
    return home / ".elan" / "bin" / "lean"


def _resolve_lake_bin() -> Path:
    env_bin = _value("lake_bin", "LAKE_BIN", "")
    if env_bin:
        return Path(str(env_bin))
    found = shutil.which("lake")
    if found:
        return Path(found)
    return Path.home() / ".elan" / "bin" / "lake"


DATA_ROOT = Path(_value("data_root", "DATA_ROOT", "/data/turing-language-lab/omni-modal"))
LAB_DATA_ROOT = Path(_value("lab_data_root", "LAB_DATA_ROOT", DATA_ROOT.parent))
PARENTS_ROOT = Path(_value("parents_root", "PARENTS_ROOT", DATA_ROOT / "parents"))
PARENT_MANIFEST = Path(_value("parent_manifest", "PARENT_MANIFEST", PARENTS_ROOT / "parent-manifest.json"))
DONOR_DIR = Path(_value("donor_dir", "DONOR_DIR", PROJECT_ROOT / "models/qwen3.5-0.8b-base"))
WHISPER_DIR = Path(_value("whisper_dir", "WHISPER_DIR", DATA_ROOT / "models/whisper-small"))
MIMI_DIR = Path(_value("mimi_dir", "MIMI_DIR", DATA_ROOT / "models/mimi"))
SNAC_DIR = Path(_value("snac_dir", "SNAC_DIR", DATA_ROOT / "models/snac_24khz"))
SOURCES_DIR = Path(_value("sources_dir", "SOURCES_DIR", DATA_ROOT / "sources"))
PREPARED_V3_DIR = Path(_value("prepared_v3_dir", "PREPARED_V3_DIR", DATA_ROOT / "prepared-v3"))
BENCHMARKS_ROOT = Path(_value("benchmarks_root", "BENCHMARKS_ROOT", DATA_ROOT / "benchmarks"))
GROUNDED_EPOCH_DIR = Path(_value("grounded_epoch_dir", "GROUNDED_EPOCH_DIR", LAB_DATA_ROOT / "visual-sft/grounded-epoch"))
MIXED_SFT_DIR = Path(_value("mixed_sft_dir", "MIXED_SFT_DIR", LAB_DATA_ROOT / "mixed-instruction-sft"))
PARENT_CHECKPOINT = Path(_value("parent_checkpoint", "PARENT_CHECKPOINT", PARENTS_ROOT / "phase2b-agent-2500"))
TRAIN_DATA = Path(_value("train_data", "TRAIN_DATA", DATA_ROOT / "prepared-v3/phase-2b-32k"))
EVAL_TASKS = Path(_value("eval_tasks", "EVAL_TASKS", DATA_ROOT / "prepared-v3/phase-4-rlvr/eval-tasks-corrected.jsonl"))
RL_DIR = Path(_value("rl_dir", "RL_DIR", DATA_ROOT / "master-corpus-v1/rl"))
SFT_V3_DIR = Path(_value("sft_v3_dir", "SFT_V3_DIR", DATA_ROOT / "master-corpus-v1/sft"))
SFT_V3_BIN_DIR = Path(
    _value(
        "sft_v3_bin_dir",
        "SFT_V3_BIN_DIR",
        DATA_ROOT / "master-corpus-v1/sft_bin_v3_joint_curriculum",
    )
)
CPT_DIR = Path(_value("cpt_dir", "CPT_DIR", DATA_ROOT / "master-corpus-v1/pt_cpt_core_fp"))
ANCHOR_BIN = Path(
    _value("anchor_bin", "ANCHOR_BIN", DATA_ROOT / "master-corpus-v1/pt_cpt/papers_anchor.bin")
)
AGENTIC_TASKS_PATH = Path(_value("agentic_tasks_path", "AGENTIC_TASKS_PATH", DATA_ROOT / "prepared-v3/phase-4b-agentic/tasks.jsonl"))
KNOWLEDGE_DB = Path(_value("knowledge_db", "KNOWLEDGE_DB", DATA_ROOT / "prepared-v3/phase-4b-knowledge/knowledge_fts5.sqlite"))
RL_V3_OUT_DIR = Path(_value("rl_v3_out_dir", "RL_V3_OUT_DIR", DATA_ROOT / "stage4-rl-v3-modular"))
SFT_V3_RUN_DIR = Path(_value("sft_v3_run_dir", "SFT_V3_RUN_DIR", DATA_ROOT / "sft-v3-joint-curriculum-fusedval"))
FINEWEB_124M_DIR = Path(_value("fineweb_124m_dir", "FINEWEB_124M_DIR", DATA_ROOT / "pretrain-124m-fineweb"))
PRETRAIN_124M_RUNS_DIR = Path(_value("pretrain_124m_runs_dir", "PRETRAIN_124M_RUNS_DIR", DATA_ROOT / "pretrain-124m-runs"))
MATHLIB_DIR = Path(_value("mathlib_dir", "MATHLIB_DIR", Path.home() / "mathlib_src"))
LEAN_BIN = _resolve_lean_bin()
FALLBACK_LEAN_BIN = Path(_value("fallback_lean_bin", "FALLBACK_LEAN_BIN", Path.home() / ".elan/bin/lean"))
LAKE_BIN = _resolve_lake_bin()
SHM_TMP_ROOT = _resolve_shm_root()
SANDBOX_BACKEND = str(_value("sandbox_backend", "SANDBOX_BACKEND", "auto")).strip().lower()
SANDBOX_MEM_MB = int(_value("sandbox_mem_mb", "SANDBOX_MEM_MB", 3072))
SANDBOX_FSIZE_MB = int(_value("sandbox_fsize_mb", "SANDBOX_FSIZE_MB", 64))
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
TF32 = str(_value("tf32", "TF32", MATMUL_PRECISION in {"high", "medium"})).lower() not in {"0", "false", "no"}
EXTENDED_TRITON = str(_value("extended_triton", "EXTENDED_TRITON", "1")).strip().lower() not in {
    "0",
    "false",
    "no",
    "off",
}
RL_MAX_PACK_TOKENS = int(_value("rl_max_pack_tokens", "RL_MAX_PACK_TOKENS", 6144))
RL_MAX_EPISODE_TOKENS = 12288
RL_MAX_TURN_TOKENS = 2048
RL_MAX_TURNS = 10


def configure_torch(torch_module, *, tf32: bool = TF32) -> None:
    """Apply measured-safe global CUDA/CPU knobs."""
    if CPU_THREADS > 0:
        torch_module.set_num_threads(CPU_THREADS)
    precision = "tf32" if tf32 else "ieee"
    torch_module.backends.cuda.matmul.fp32_precision = precision
    torch_module.backends.cudnn.fp32_precision = precision
    # Keep FP32 partial sums for the 248k-wide vocabulary gradient reduction.
    torch_module.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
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
