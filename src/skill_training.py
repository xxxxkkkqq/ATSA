# SPDX-License-Identifier: Apache-2.0

"""Bind verified episodes to a sampler reservation and apply one packed update."""

from __future__ import annotations

from dataclasses import dataclass
import math

import torch

from src.core.blocks import VOCAB, build_packed_metadata
from src.core.ce_loss import build_sweep2_schedule, sharded_tied_ce_loss
from src.cpt_streams import DEFAULT_EOS_ID
from src.omni_data import _extract_episode_targets
from src.rlvr_verifiers import has_explicit_cot_leak
from src.sft_loss_mask import (
    CHATML_ROLE_NORMALIZATION, IM_END, IM_START, MULTIMODAL_PAD_TOKEN_IDS,
    audit_chatml_loss_mask, encode_assistant_only_episode, format_tools_system_block,
)
from src.skill_replay_step import Sample, StepLoss, _digest, _merge_spans, clip_gradients
from src.skill_sampler import Item


@dataclass(frozen=True, slots=True)
class Episode:
    ids: tuple[int, ...]
    mask: tuple[bool, ...]
    failed_spans: tuple[tuple[int, int], ...] = ()

    @property
    def targets(self):
        return tuple(token for token, active in zip(self.ids, self.mask, strict=True) if active)

    def bind(self, source, task_id, family, skill, assisted):
        if len(self.ids) != len(self.mask):
            raise ValueError("Token and mask lengths differ")
        sample = Sample.from_mask(source, task_id, family, self.mask,
                                  failed_spans=self.failed_spans, assisted=assisted)
        digest = _digest([vars(sample), skill, self.ids, self.mask, self.failed_spans])
        return sample, digest


@dataclass(frozen=True, slots=True)
class Record:
    item: Item
    base: Episode
    assisted: Episode | None = None


def _check_ids(tok, ids):
    # The tied projection is padded beyond the last decodable tokenizer ID.
    limit = min(len(tok), VOCAB) if hasattr(tok, "__len__") else VOCAB
    if any(type(token) is not int or not 0 <= token < limit for token in ids):
        raise ValueError("Expected in-vocabulary integer tokens")
    if has_explicit_cot_leak(tok.decode(list(ids), skip_special_tokens=False), ids):
        raise ValueError("Explicit reasoning markers are forbidden")


def _normalize(messages):
    normalized = []
    for message in messages:
        if not isinstance(message, dict) or message.get("tool_calls"):
            raise ValueError("Render tool actions in the message content before encoding")
        role = CHATML_ROLE_NORMALIZATION.get(str(message.get("role")).strip().lower())
        content = message.get("content")
        loss = message.get("loss", True)
        if not role or not isinstance(content, str) or not content.strip() or type(loss) is not bool:
            raise ValueError("Invalid role, empty message or ambiguous loss flag")
        if IM_START in content or IM_END in content or has_explicit_cot_leak(content):
            raise ValueError("Invalid control marker in message content")
        normalized.append(dict(role=role, content=content, loss=loss))
    return normalized


def _chat_episode(tok, messages, tools):
    encoded = encode_assistant_only_episode(tok, messages, tools=tools, forbid_explicit_cot=True)
    ids, mask = encoded.input_ids, encoded.target_mask
    _check_ids(tok, ids)
    if DEFAULT_EOS_ID in ids:
        raise ValueError("Unexpected document boundary inside ChatML")
    if not audit_chatml_loss_mask(tok, ids, mask)["ok"]:
        raise ValueError("Assistant-only mask audit failed")

    # Tool definitions can create one additional leading system turn. Bind every
    # assistant body to its original loss flag, including the closing token.
    start_id, = tok.encode(IM_START, add_special_tokens=False)
    end_id, = tok.encode(IM_END, add_special_tokens=False)
    starts = [i for i, token in enumerate(ids) if token == start_id]
    ends = [i for i, token in enumerate(ids) if token == end_id]
    offset = int(bool(tools) and messages[0]["role"] != "system")
    if len(starts) != len(ends) or len(starts) != len(messages) + offset:
        raise ValueError("Unexpected ChatML boundaries")
    header = tok.encode(f"{IM_START}assistant\n", add_special_tokens=False)
    failed = []
    expected = [False] * len(ids)
    for index, message in enumerate(messages, start=offset):
        if message["role"] != "assistant":
            continue
        begin, end = starts[index] + len(header), ends[index] + 1
        if begin >= end - 1 or ids[starts[index]:begin] != tuple(header):
            raise ValueError("Malformed or empty assistant turn")
        if not message["loss"]:
            failed.append((begin, end))
        else:
            for pos in range(begin, end):
                expected[pos] = ids[pos] not in MULTIMODAL_PAD_TOKEN_IDS
    if tuple(expected) != mask:
        raise ValueError("Assistant supervision differs from the approved turns")
    return Episode(ids, mask, tuple(failed))


def encode_chat(tok, messages, *, source, task_id, family, skill, split,
                tools=None, assisted_messages=None):
    """Encode approved ChatML. Mark each failed assistant turn with loss=False."""
    if split != "train":
        raise ValueError("Expected an approved training split")
    if tools is not None and not isinstance(tools, str):
        tools = tuple(tools)
    block = format_tools_system_block(tools)
    if IM_START in block or IM_END in block or has_explicit_cot_leak(block):
        raise ValueError("Invalid control marker in tool definitions")
    messages = _normalize(messages)
    base = _chat_episode(tok, messages, tools if block else None)
    sample, digest = base.bind(source, task_id, family, skill, False)
    if assisted_messages is None:
        return Record(Item(sample, skill, digest), base)

    hinted = _normalize(assisted_messages)
    for plain, extra in zip(messages, hinted, strict=True):
        if plain != extra and not (plain["role"] == extra["role"] == "user"
                                   and plain["loss"] == extra["loss"]):
            raise ValueError("Assistance may change only the user content")
    assisted = _chat_episode(tok, hinted, tools if block else None)
    if base.ids == assisted.ids or base.targets != assisted.targets:
        raise ValueError("Expected distinct inputs with identical target sequences")
    other, other_digest = assisted.bind(source, task_id, family, skill, True)
    return Record(Item(sample, skill, digest, other, other_digest), base, assisted)


def encode_cpt(tok, ids, *, source, task_id, family, skill, split, eos_id=DEFAULT_EOS_ID):
    """Encode a single complete document, predicting only within its boundaries."""
    ids = tuple(ids)
    if (split != "train" or type(eos_id) is not int or len(ids) < 2 or ids[-1] != eos_id
            or eos_id in ids[:-1] or not MULTIMODAL_PAD_TOKEN_IDS.isdisjoint(ids)):
        raise ValueError("Expected exactly one complete text training document")
    _check_ids(tok, ids)
    base = Episode(ids, (False,) + (True,) * (len(ids) - 1))
    sample, digest = base.bind(source, task_id, family, skill, False)
    return Record(Item(sample, skill, digest), base)


@dataclass(frozen=True)
class Batch:
    lengths: list[int]
    ids: torch.Tensor
    predictors: torch.Tensor
    labels: torch.Tensor
    spans: tuple[tuple[str, int], ...]


def _resolve(records, sample, expected_digest):
    try:
        record = records[sample.source, sample.task_id]
    except KeyError as exc:
        raise ValueError("Missing reserved task") from exc
    if sample.assisted:
        episode, variant, digest = record.assisted, record.item.assisted, record.item.assisted_digest
    else:
        episode, variant, digest = record.base, record.item.base, record.item.digest
    if episode is None or variant != sample or digest != expected_digest:
        raise ValueError("Task or reserved variant changed")
    binding = episode.bind(sample.source, sample.task_id, sample.family,
                           record.item.skill, sample.assisted)
    if binding != (sample, expected_digest):
        raise ValueError("Episode tokens, mask or failed actions changed")
    return episode


def pack_plan(plan, records):
    """Resolve and check every reservation before the first model forward."""
    if len(plan.digests) != len(plan.samples):
        raise ValueError("Missing or extra episode digests")
    digests = iter(plan.digests)
    batches = []
    for samples in plan.batches:
        ids, mask, offsets = [], [], [0]
        for sample in samples:
            episode = _resolve(records, sample, next(digests))
            ids.extend(episode.ids)
            mask.extend(episode.mask)
            offsets.append(len(ids))
        tokens = torch.tensor(ids, dtype=torch.long)
        active = torch.tensor(mask, dtype=torch.bool)
        predictors, labels = _extract_episode_targets(tokens, active, offsets)
        if (not labels.numel() or predictors[-1] or not torch.equal(predictors[:-1], active[1:])
                or not torch.equal(labels, tokens[active])):
            raise ValueError("Causal shift changed target order or episode boundaries")
        spans = _merge_spans((sample.source, sample.targets) for sample in samples)
        batches.append(Batch([sample.input_tokens for sample in samples], tokens,
                             predictors, labels, spans))
    return tuple(batches)


def forward_packed(engine, batch):
    """Return hidden rows for active predictors in their original packed order."""
    weight = engine.core.embed_tokens.weight
    device = weight.device
    packed = build_packed_metadata(batch.lengths, device)
    schedule = build_sweep2_schedule(packed, batch.predictors.to(device),
                                     target_mask_cpu=batch.predictors.numpy())
    hidden = engine.forward_packed(packed, schedule, input_ids=batch.ids.to(device))
    return hidden[schedule.loss_subindices], weight


def _accumulate(engine, batches, loss, forward_fn, ce_fn):
    try:
        for batch in batches:
            hidden, weight = forward_fn(engine, batch)
            labels = batch.labels.to(hidden.device)
            loss.loss(hidden, labels, weight, batch.spans, ce_fn).backward()
        return loss.finish()
    finally:
        if getattr(engine, "sweep2_moe", None) is not None:
            engine.sweep2_moe.reset_step_stats()


def _optimizer_settings(engine, optimizer):
    parameters = [p for group in optimizer.param_groups for p in group["params"] if p.requires_grad]
    trainable = {id(p) for p in engine.parameters() if p.requires_grad}
    if len(parameters) != len(trainable) or {id(p) for p in parameters} != trainable:
        raise ValueError("Optimizer groups must cover each trainable parameter exactly once")
    rates = [float(group["lr"]) for group in optimizer.param_groups]
    if not all(math.isfinite(rate) and rate >= 0 for rate in rates) or not any(rates):
        raise ValueError("Invalid or inactive optimizer learning rates")
    return parameters, rates


def train_step(engine, optimizer, sampler, audit, records, *, max_norm, check,
               forward_fn=forward_packed, ce_fn=sharded_tied_ce_loss):
    """Apply one reservation after all window checks. The highest group rate is
    the reference scalar for exposure accounting. The ordered rates are logged.

    The caller owns the scheduler, evaluation clock and checkpoint transaction.
    If an update fails, restore the last complete state before retrying. An
    optimizer can modify parameters or moments before raising an exception.
    """
    if not callable(check) or sampler.step != audit.step:
        raise ValueError("A window check and synchronized training cursors are required")
    if not engine.training or not torch.is_grad_enabled():
        raise ValueError("Training mode and gradient tracking must be active")
    optimizer.zero_grad(set_to_none=True)
    parameters, rates = _optimizer_settings(engine, optimizer)
    plan = sampler.plan()
    batches = pack_plan(plan, records)
    loss = StepLoss(plan.weights, plan.batches)

    @torch.no_grad()
    def update():
        if optimizer.step() is False:
            raise ValueError("Optimizer skipped the update")
        torch.nn.utils.get_total_norm(parameters, norm_type=math.inf, error_if_nonfinite=True)

    def gate(reports):
        decision = check(reports)
        if decision is not None and decision is not True:
            raise ValueError("Window check rejected the update")

    try:
        metrics = _accumulate(engine, batches, loss, forward_fn, ce_fn)
        if not any(p.grad is not None for group, rate in zip(optimizer.param_groups, rates)
                   if rate > 0 for p in group["params"]):
            raise ValueError("No gradient in an active learning rate group")
        norm, clip = clip_gradients(parameters, max_norm)
        reports = audit.commit(plan.step, plan.stage, plan.weights, plan.samples, metrics,
                               lr=max(rates), clip=clip, check=gate,
                               apply=lambda: sampler.commit(plan, apply=update))
    except BaseException:
        optimizer.zero_grad(set_to_none=True)
        raise
    return dict(step=plan.step, plan_digest=plan.digest, stage=plan.stage, phase=plan.phase,
                percent=plan.percent, sources=metrics, norm=norm, clip=clip, lr=max(rates),
                group_lrs=rates, windows=reports, microbatches=len(batches),
                input_tokens=sum(s.input_tokens for s in plan.samples),
                targets=sum(s.targets for s in plan.samples))
