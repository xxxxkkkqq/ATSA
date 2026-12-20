from __future__ import annotations

import hashlib
from collections import defaultdict
from typing import Any, Sequence

import numpy as np


SFT_STAGE_LENGTHS = (8192, 16384, 32768, 65536, 131072, 262144)
SFT_STAGE_DIFFICULTY_TIERS = (0, 1, 2, 3, 3, 3)
SFT_STAGE_MIN_CONTEXT = (1, 8193, 16385, 32769, 65537, 131073)
SFT_SPLIT_FRACTION = 0.1


def sft_length_stage(token_length: int) -> int:
    length = int(token_length)
    if length < 1 or length > SFT_STAGE_LENGTHS[-1]:
        raise ValueError(f"SFT window length outside 1..{SFT_STAGE_LENGTHS[-1]}: {length}")
    for stage, upper in enumerate(SFT_STAGE_LENGTHS):
        if length <= upper:
            return stage
    raise AssertionError("unreachable SFT length stage")


def sft_difficulty_tier(
    domain: str, sup_tokens: int, n_asst: int, n_tool: int
) -> int:
    deep_research_domains = {"frontier_cs_research_2026", "ml_posttrain_research_2026"}
    foundational_domains = {
        "formal_logic",
        "opus55_general_reasoning",
        "scientific_pde_2026",
        "lean4_formal",
    }
    if n_tool == 0:
        if (
            n_asst <= 1
            and sup_tokens <= 768
            and (domain in foundational_domains or domain == "coding_agent_2026")
        ):
            return 0
        return 1
    if n_tool <= 6 and domain not in deep_research_domains:
        return 2
    return 3


def assign_sft_splits(source_samples: Sequence[dict[str, Any]]) -> dict[int, str]:
    cohorts: dict[tuple[int, int], list[tuple[bytes, int]]] = defaultdict(list)
    for sample in source_samples:
        row_index = int(sample["row_index"])
        identity = f"{sample['source_dataset']}\0{sample['sample_id']}".encode("utf-8")
        digest = hashlib.sha256(identity).digest()
        cohort = (int(sample["max_window_stage"]), int(sample["max_difficulty_tier"]))
        cohorts[cohort].append((digest, row_index))

    assignments: dict[int, str] = {}
    for members in cohorts.values():
        members.sort()
        count = len(members)
        if count < 3:
            assignments.update((row_index, "train") for _digest, row_index in members)
            continue
        val_count = max(1, round(count * SFT_SPLIT_FRACTION))
        test_count = max(1, round(count * SFT_SPLIT_FRACTION))
        if val_count + test_count >= count:
            val_count = test_count = 1
        for index, (_digest, row_index) in enumerate(members):
            split = "val" if index < val_count else "test" if index < val_count + test_count else "train"
            assignments[row_index] = split
    return assignments


def sft_stage_cohort_mask(stage: int, token_lengths: np.ndarray, difficulty_tiers: np.ndarray) -> np.ndarray:
    stage = int(stage)
    if not 0 <= stage < len(SFT_STAGE_LENGTHS):
        raise ValueError(f"invalid SFT curriculum stage: {stage}")
    lengths = np.asarray(token_lengths)
    tiers = np.asarray(difficulty_tiers)
    if lengths.shape != tiers.shape:
        raise ValueError("SFT window lengths and difficulty tiers must have matching shapes")
    return (
        (lengths >= SFT_STAGE_MIN_CONTEXT[stage])
        & (lengths <= SFT_STAGE_LENGTHS[stage])
        & (tiers >= 0)
        & (tiers <= SFT_STAGE_DIFFICULTY_TIERS[stage])
    )


def sft_stage_cohort(stage: int, token_length: int, difficulty_tier: int) -> bool:
    return bool(
        sft_stage_cohort_mask(
            stage,
            np.asarray([token_length]),
            np.asarray([difficulty_tier]),
        )[0]
    )


