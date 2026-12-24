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

    ids: list[int] = []
    ranges: list[tuple[int, int]] = []
    n_asst = 0
    n_tool = 0
    nl_toks = tokenizer.encode("\n", add_special_tokens=False)
    for role, content, supervise in normalized:
        if role == "tool":
            n_tool += 1
        turn_start = len(ids)
        head_toks = tokenizer.encode(f"{IM_START}{role}\n", add_special_tokens=False)
        body_toks = tokenizer.encode(f"{IM_START}{role}\n{content}{IM_END}", add_special_tokens=False)
        # Guard against BPE merge crossing the `\n` boundary after `<|im_start|>role\n`
        if len(body_toks) <= len(head_toks) or body_toks[: len(head_toks)] != head_toks:
            content_toks = tokenizer.encode(f"{content}{IM_END}", add_special_tokens=False)
            body_toks = head_toks + content_toks
        # `<|im_end|>` is a special boundary token so appending `\n` never merges across it
        full_toks = body_toks + nl_toks
        ids.extend(full_toks)
        if supervise:
            lo = turn_start + len(head_toks)
            hi = turn_start + len(body_toks)
            if hi > lo:
                ranges.append((lo, hi))
                n_asst += 1

    seq_len = len(ids)
    if seq_len < 2 or not ranges:
        raise ValueError("SFT episode produced zero supervised assistant tokens")
    if max_tokens is not None and seq_len > max_tokens:
        raise ValueError(f"SFT episode length {seq_len} exceeds max_tokens {max_tokens}")
    if forbid_explicit_cot and (THINK_START_TOKEN_ID in ids or THINK_END_TOKEN_ID in ids):
        raise ValueError("explicit Qwen3.5 <think>/<thought> control token forbidden in ATSA SFT")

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
        num_assistant_turns=n_asst,
        num_tool_turns=n_tool,
    )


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
        full_ep = encode_assistant_only_episode(
            tokenizer,
            messages,
            tools=tools,
            forbid_explicit_cot=forbid_explicit_cot,
        )
        if len(full_ep.input_ids) <= max_tok:
            return [full_ep]
    except ValueError:
        pass

    norm_msgs: list[dict[str, Any]] = []
    for raw in messages:
        if not isinstance(raw, dict):
            continue
        raw_role = str(raw.get("role") or "").strip().lower()
        role = CHATML_ROLE_NORMALIZATION.get(raw_role)
        content = str(raw.get("content") or "")
        if role is None or not content:
            continue
        allow_loss = (role == "assistant") and (raw.get("loss", True) is not False)
        norm_msgs.append({"role": role, "content": content, "loss": allow_loss})

    if not norm_msgs or not any(m["loss"] for m in norm_msgs):
        return []

    def _turn_tok_est(m: dict[str, Any]) -> int:
        return (
            len(
                tokenizer.encode(
                    f"{IM_START}{m['role']}\n{m['content']}{IM_END}\n",
                    add_special_tokens=False,
                )
            )
            + 2
        )

    turn_lens = [_turn_tok_est(m) for m in norm_msgs]

    prefix_end = 0
    prefix_budget_cap = int(max_tok * 0.45)
    prefix_toks = 0
    idx = 0
    while idx < len(norm_msgs) and norm_msgs[idx]["role"] == "system":
        if prefix_toks + turn_lens[idx] <= prefix_budget_cap:
            prefix_toks += turn_lens[idx]
            prefix_end = idx + 1
            idx += 1
        else:
            break
    if idx < len(norm_msgs) and norm_msgs[idx]["role"] == "user":
        if prefix_toks + turn_lens[idx] <= prefix_budget_cap:
            prefix_toks += turn_lens[idx]
            prefix_end = idx + 1

    anchor_prefix = [
        {"role": m["role"], "content": m["content"], "loss": False}
        for m in norm_msgs[:prefix_end]
    ]
    tools_toks = 0
    if tools:
        tools_str = tools if isinstance(tools, str) else json.dumps(list(tools), ensure_ascii=False)
        tools_toks = len(tokenizer.encode(tools_str, add_special_tokens=False)) + 16
        if prefix_toks + tools_toks > prefix_budget_cap:
            tools = None
            tools_toks = 0

    base_prefix_toks = prefix_toks + tools_toks
    windows: list[MaskedSFTEpisode] = []
    cur = prefix_end
    n_turns = len(norm_msgs)

    while cur < n_turns:
        if turn_lens[cur] + base_prefix_toks > max_tok - 16:
            if norm_msgs[cur]["loss"] and turn_lens[cur] <= max_tok - 16:
                ctx_single: list[dict[str, Any]] = []
                if cur > 0 and turn_lens[cur - 1] + turn_lens[cur] <= max_tok - 16:
                    ctx_single.append(
                        {
                            "role": norm_msgs[cur - 1]["role"],
                            "content": norm_msgs[cur - 1]["content"],
                            "loss": False,
                        }
                    )
                ctx_single.append(dict(norm_msgs[cur]))
                try:
                    ep_s = encode_assistant_only_episode(
                        tokenizer,
                        ctx_single,
                        forbid_explicit_cot=forbid_explicit_cot,
                        max_tokens=max_tok,
                    )
                    windows.append(ep_s)
                except ValueError:
                    pass
            cur += 1
            continue

        overlap_msgs: list[dict[str, Any]] = []
        overlap_toks = 0
        if context_overlap_turns > 0 and cur > prefix_end:
            ov_cap = max(0, int((max_tok - base_prefix_toks) * 0.25))
            ov_start = max(prefix_end, cur - int(context_overlap_turns))
            cand_ov = list(range(ov_start, cur))
            for ov_i in reversed(cand_ov):
                if overlap_toks + turn_lens[ov_i] <= ov_cap:
                    overlap_msgs.insert(
                        0,
                        {
                            "role": norm_msgs[ov_i]["role"],
                            "content": norm_msgs[ov_i]["content"],
                            "loss": False,
                        },
                    )
                    overlap_toks += turn_lens[ov_i]
                else:
                    break

        used_toks = base_prefix_toks + overlap_toks
        body_msgs: list[dict[str, Any]] = []
        end_cur = cur
        while end_cur < n_turns:
            t_len = turn_lens[end_cur]
            if used_toks + t_len > max_tok - 8:
                break
            body_msgs.append(dict(norm_msgs[end_cur]))
            used_toks += t_len
            end_cur += 1

        if end_cur == cur:
            cur += 1
            continue

        if any(m["loss"] for m in body_msgs):
            cand_window = anchor_prefix + overlap_msgs + body_msgs
            if cand_window and cand_window[0]["role"] == "assistant" and cur > 0:
                prev_m = norm_msgs[cur - 1]
                if used_toks + turn_lens[cur - 1] <= max_tok - 8:
                    cand_window.insert(
                        0, {"role": prev_m["role"], "content": prev_m["content"], "loss": False}
                    )
            while body_msgs:
                try:
                    ep_w = encode_assistant_only_episode(
                        tokenizer,
                        cand_window,
                        tools=tools,
                        forbid_explicit_cot=forbid_explicit_cot,
                        max_tokens=max_tok,
                    )
                    windows.append(ep_w)
                    break
                except ValueError:
                    if len(body_msgs) <= 1:
                        break
                    body_msgs.pop()
                    end_cur -= 1
                    if not any(m["loss"] for m in body_msgs):
                        break
                    cand_window = anchor_prefix + overlap_msgs + body_msgs

        cur = max(cur + 1, end_cur)

    return windows
