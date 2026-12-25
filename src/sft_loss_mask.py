# Copyright 2026 Keqin Xie
# SPDX-License-Identifier: Apache-2.0

"""Strict assistant-only SFT encoding & loss-mask integrity verification.

Enforces the invariant that SFT cross-entropy loss is computed EXCLUSIVELY on
model-generated assistant content (responses, `<tool_call>` blocks, and self-correction
actions + closing `<|im_end|>`), with ZERO loss on:
  - `system` instructions,
  - `tools` schema definitions,
  - `user` prompts / requests,
  - `tool` return values / sandbox stdout / search results,
  - environment observations (`observation` / `environment` / `developer`),
  - `<|im_start|>{role}\\n` turn headers and trailing `\\n` separators,
  - multimodal anchor pad tokens (`<|image_pad|>`, `<|video_pad|>`, `<|audio_pad|>`).
"""

from __future__ import annotations

from dataclasses import dataclass
import json
import re
from typing import Any, Sequence

import torch

from src.omni_data import _extract_episode_targets

IM_START = "<|im_start|>"
IM_END = "<|im_end|>"
THINK_START_TOKEN_ID = 248068
THINK_END_TOKEN_ID = 248069
MULTIMODAL_PAD_TOKEN_IDS = frozenset({248056, 248057, 248076})

NON_SUPERVISED_ROLES = frozenset(
    {"system", "user", "tool", "observation", "environment", "developer", "function", "tool_response"}
)
CHATML_ROLE_NORMALIZATION = {
    "system": "system",
    "developer": "system",
    "user": "user",
    "assistant": "assistant",
    "tool": "tool",
    "tool_response": "tool",
    "function": "tool",
    "observation": "tool",
    "environment": "tool",
}
_HEADER_RE = re.compile(r"<\|im_start\|>([a-zA-Z0-9_]+)\n")


@dataclass(frozen=True)
class MaskedSFTEpisode:
    input_ids: tuple[int, ...]
    target_mask: tuple[bool, ...]
    supervised_ranges: tuple[tuple[int, int], ...]
    num_assistant_turns: int
    num_tool_turns: int


def format_tools_system_block(tools: Sequence[dict[str, Any]] | str | None) -> str:
    """Serialize tool definitions into a deterministic non-supervised system block."""
    if not tools:
        return ""
    if isinstance(tools, str):
        body = tools.strip()
    else:
        body = json.dumps(list(tools), ensure_ascii=False, separators=(",", ":"))
    if not body:
        return ""
    return f"<tools>\n{body}\n</tools>"


@dataclass(frozen=True, slots=True)
class _EncodedTurn:
    role: str
    ids: list[int]
    target: tuple[int, int] | None


def _encode_turns(
    tokenizer: Any,
    messages: Sequence[dict[str, Any] | tuple[str, str]],
    tools: Sequence[dict[str, Any]] | str | None,
    forbid_explicit_cot: bool,
) -> list[_EncodedTurn]:
    normalized: list[tuple[str, str, bool]] = []
    for raw in messages:
        if isinstance(raw, dict):
            raw_role = str(raw.get("role") or "").strip().lower()
            content = str(raw.get("content") or "")
            allow_loss = raw.get("loss", True) is not False
        else:
            raw_role, content = str(raw[0]).strip().lower(), str(raw[1])
            allow_loss = True
        role = CHATML_ROLE_NORMALIZATION.get(raw_role)
        if role is None:
            raise ValueError(f"unsupported chat role for SFT masking: {raw_role!r}")
        if not content:
            continue
        supervise = (role == "assistant") and allow_loss
        normalized.append((role, content, supervise))

    tools_block = format_tools_system_block(tools)
    if tools_block:
        if normalized and normalized[0][0] == "system":
            r0, c0, _ = normalized[0]
            normalized[0] = (r0, f"{c0.rstrip()}\n\n{tools_block}", False)
        else:
            normalized.insert(0, ("system", tools_block, False))

    if not normalized:
        raise ValueError("cannot encode empty SFT conversation")

    turns: list[_EncodedTurn] = []
    nl_toks = tokenizer.encode("\n", add_special_tokens=False)
    for role, content, supervise in normalized:
        head_toks = tokenizer.encode(f"{IM_START}{role}\n", add_special_tokens=False)
        body_toks = tokenizer.encode(f"{IM_START}{role}\n{content}{IM_END}", add_special_tokens=False)
        # Guard against BPE merge crossing the `\n` boundary after `<|im_start|>role\n`
        if len(body_toks) <= len(head_toks) or body_toks[: len(head_toks)] != head_toks:
            content_toks = tokenizer.encode(f"{content}{IM_END}", add_special_tokens=False)
            body_toks = head_toks + content_toks
        # `<|im_end|>` is a special boundary token so appending `\n` never merges across it
        full_toks = body_toks + nl_toks
        if forbid_explicit_cot and (THINK_START_TOKEN_ID in full_toks or THINK_END_TOKEN_ID in full_toks):
            raise ValueError("explicit Qwen3.5 <think>/<thought> control token forbidden in ATSA SFT")
        target = (len(head_toks), len(body_toks)) if supervise and len(body_toks) > len(head_toks) else None
        turns.append(_EncodedTurn(role, full_toks, target))
    return turns


def _assemble_episode(
    turns: Sequence[_EncodedTurn], *, supervise_from: int = 0, max_tokens: int | None = None,
) -> MaskedSFTEpisode:
    ids: list[int] = []
    ranges: list[tuple[int, int]] = []
    for index, turn in enumerate(turns):
        if index >= supervise_from and turn.target is not None:
            lo, hi = turn.target
            ranges.append((len(ids) + lo, len(ids) + hi))
        ids.extend(turn.ids)
    seq_len = len(ids)
    if seq_len < 2 or not ranges:
        raise ValueError("SFT episode produced zero supervised assistant tokens")
    if max_tokens is not None and seq_len > max_tokens:
        raise ValueError(f"SFT episode length {seq_len} exceeds max_tokens {max_tokens}")

    mask = [False] * seq_len
    supervised_ranges: list[tuple[int, int]] = []
    # Skip sensory placeholders within assistant turns and keep spans aligned
    # with the mask for callers that read supervised_ranges.
    for lo, hi in ranges:
        start = lo
        for p in range(lo, hi):
            if ids[p] in MULTIMODAL_PAD_TOKEN_IDS:
                if start < p:
                    supervised_ranges.append((start, p))
                start = p + 1
            else:
                mask[p] = True
        if start < hi:
            supervised_ranges.append((start, hi))

    return MaskedSFTEpisode(
        input_ids=tuple(ids),
        target_mask=tuple(mask),
        supervised_ranges=tuple(supervised_ranges),
        num_assistant_turns=len(ranges),
        num_tool_turns=sum(turn.role == "tool" for turn in turns),
    )


def encode_assistant_only_episode(
    tokenizer: Any,
    messages: Sequence[dict[str, Any] | tuple[str, str]],
    *,
    tools: Sequence[dict[str, Any]] | str | None = None,
    forbid_explicit_cot: bool = True,
    max_tokens: int | None = None,
) -> MaskedSFTEpisode:
    """Tokenize ChatML messages with STRICT assistant-only `target_mask`.

    Optional `tools` definitions are injected into the `system` turn (strictly `target_mask=False`).
    Any message dict with `"loss": False` is also strictly unmasked (`target_mask=False`).
    """
    turns = _encode_turns(tokenizer, messages, tools, forbid_explicit_cot)
    return _assemble_episode(turns, max_tokens=max_tokens)


def audit_chatml_loss_mask(
    tokenizer: Any,
    input_ids: Sequence[int],
    target_mask: Sequence[bool],
) -> dict[str, Any]:
    """Token-level forensic verification that ONLY assistant content + `<|im_end|>` has `target_mask=True`."""
    if len(input_ids) != len(target_mask):
        raise ValueError("input_ids and target_mask length mismatch")
    im_start_id = tokenizer.encode(IM_START, add_special_tokens=False)[0]
    im_end_id = tokenizer.encode(IM_END, add_special_tokens=False)[0]
    n = len(input_ids)
    starts = [i for i, t in enumerate(input_ids) if t == im_start_id]
    if not starts:
        raise ValueError("episode contains no <|im_start|> ChatML boundaries")

    violations: list[str] = []
    supervised_assistant_tokens = 0
    unmasked_non_assistant_tokens = 0

    if starts[0] > 0 and any(target_mask[: starts[0]]):
        violations.append(f"pre_chatml tokens [0:{starts[0]}] have target_mask=True")

    for i, tid in enumerate(input_ids):
        if tid in MULTIMODAL_PAD_TOKEN_IDS and target_mask[i]:
            violations.append(f"multimodal pad token {tid} at pos {i} has target_mask=True")
        if tid in (THINK_START_TOKEN_ID, THINK_END_TOKEN_ID):
            violations.append(f"explicit <think> control token {tid} at pos {i}")

    for idx_s, s in enumerate(starts):
        e = starts[idx_s + 1] if idx_s + 1 < len(starts) else n
        head_txt = tokenizer.decode(list(input_ids[s : min(s + 6, e)]), skip_special_tokens=False)
        m = _HEADER_RE.match(head_txt)
        if not m:
            violations.append(f"malformed ChatML header at pos {s}: {head_txt!r}")
            continue
        role = m.group(1)
        hdr_len = len(tokenizer.encode(f"{IM_START}{role}\n", add_special_tokens=False))
        hdr_end = min(s + hdr_len, e)
        if any(target_mask[s:hdr_end]):
            violations.append(f"header <|im_start|>{role}\\n at [{s}:{hdr_end}] has target_mask=True")

        end_pos = None
        for p in range(hdr_end, e):
            if input_ids[p] == im_end_id:
                end_pos = p
                break
        body_end = end_pos if end_pos is not None else e

        if role == "assistant":
            supervised_assistant_tokens += sum(1 for x in target_mask[hdr_end:body_end] if x)
            if end_pos is not None:
                supervised_assistant_tokens += int(bool(target_mask[end_pos]))
        else:
            leaked_body = sum(1 for x in target_mask[hdr_end:body_end] if x)
            if leaked_body > 0:
                unmasked_non_assistant_tokens += leaked_body
                violations.append(
                    f"non-assistant role={role!r} body [{hdr_end}:{body_end}] has {leaked_body} tokens with target_mask=True"
                )
            if end_pos is not None and target_mask[end_pos]:
                unmasked_non_assistant_tokens += 1
                violations.append(f"non-assistant role={role!r} <|im_end|> at {end_pos} has target_mask=True")

        if end_pos is not None and end_pos + 1 < e:
            tail_leaks = sum(1 for x in target_mask[end_pos + 1 : e] if x)
            if tail_leaks > 0:
                unmasked_non_assistant_tokens += tail_leaks
                violations.append(
                    f"trailing separator after <|im_end|> for role={role!r} at [{end_pos+1}:{e}] has target_mask=True"
                )

    return {
        "ok": len(violations) == 0 and supervised_assistant_tokens > 0,
        "supervised_assistant_tokens": supervised_assistant_tokens,
        "unmasked_non_assistant_tokens": unmasked_non_assistant_tokens,
        "violations": violations,
    }


def verify_packed_causal_shift(
    episodes: Sequence[MaskedSFTEpisode],
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Pack episodes and verify exact +1 causal shift with zero cross-episode leakage."""
    flat_ids_list: list[int] = []
    flat_mask_list: list[bool] = []
    cu = [0]
    for ep in episodes:
        flat_ids_list.extend(ep.input_ids)
        flat_mask_list.extend(ep.target_mask)
        cu.append(cu[-1] + len(ep.input_ids))

    flat_ids = torch.tensor(flat_ids_list, dtype=torch.long)
    flat_mask = torch.tensor(flat_mask_list, dtype=torch.bool)
    pred_mask, targets = _extract_episode_targets(flat_ids, flat_mask, cu)

    # Every episode's final position must NEVER predict the next episode's first token
    for end in cu[1:]:
        assert not bool(pred_mask[end - 1].item()), f"episode boundary leak at position {end - 1}"
    # Every active predictor position p must correspond to target flat_ids[p + 1] with flat_mask[p + 1] == True
    active_pos = torch.nonzero(pred_mask, as_tuple=False).flatten()
    assert int(active_pos.numel()) == int(targets.numel())
    assert torch.equal(flat_ids[active_pos + 1], targets)
    assert bool(flat_mask[active_pos + 1].all().item())
    return flat_ids, pred_mask, targets


def window_chatml_messages_on_turn_boundaries(
    tokenizer: Any,
    messages: Sequence[dict[str, Any]],
    max_tokens: int,
    *,
    tools: Sequence[dict[str, Any]] | str | None = None,
    context_overlap_turns: int = 2,
    forbid_explicit_cot: bool = True,
) -> list[MaskedSFTEpisode]:
    """Split an ultra-long ChatML trajectory strictly on turn boundaries with ZERO mid-turn truncation
    and ZERO loss leakage on context/prefix turns.
    """
    max_tok = int(max_tokens)
    if max_tok < 64:
        raise ValueError("max_tokens must be >= 64 for turn-boundary windowing")

    try:
        turns = _encode_turns(tokenizer, messages, tools, forbid_explicit_cot)
    except ValueError:
        return []
    if not any(t.target is not None for t in turns):
        return []
    if sum(len(t.ids) for t in turns) <= max_tok:
        return [_assemble_episode(turns)]

    prefix_end = 0
    while prefix_end < len(turns) and turns[prefix_end].role == "system":
        prefix_end += 1
    if prefix_end < len(turns) and turns[prefix_end].role == "user":
        prefix_end += 1
    # A large system prompt may not fit even though its tool definitions do.
    schema = _encode_turns(tokenizer, [], tools, forbid_explicit_cot)[0] if format_tools_system_block(tools) else None
    overlap = max(0, int(context_overlap_turns))
    windows: list[MaskedSFTEpisode] = []
    cursor = prefix_end
    for first, turn in enumerate(turns):
        if first < cursor or turn.target is None or len(turn.ids) > max_tok:
            continue
        # Reserve a complete reply first. Optional context must never displace it.
        remaining = max_tok - len(turn.ids)
        prefix: list[_EncodedTurn] = []
        for anchor in turns[:prefix_end]:
            if len(anchor.ids) > remaining:
                break
            prefix.append(anchor)
            remaining -= len(anchor.ids)
        if not prefix and schema is not None and len(schema.ids) <= remaining:
            prefix.append(schema)
            remaining -= len(schema.ids)

        start = first
        while start > max(prefix_end, cursor - overlap) and len(turns[start - 1].ids) <= remaining:
            start -= 1
            remaining -= len(turns[start].ids)
        end = first + 1
        while end < len(turns) and len(turns[end].ids) <= remaining:
            remaining -= len(turns[end].ids)
            end += 1
        # Leave trailing observations for the reply they condition.
        while turns[end - 1].target is None:
            end -= 1
        windows.append(_assemble_episode(prefix + turns[start:end], supervise_from=len(prefix) + first - start))
        cursor = end
    return windows
