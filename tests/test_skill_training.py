# SPDX-License-Identifier: Apache-2.0
"""CPU checks for encoding, complete episode binding, and transactional packed updates."""

from dataclasses import replace
import re

import pytest
import torch
from torch.nn import functional as F

from src import skill_training as training
from src.skill_replay_step import ReplayAudit
from src.skill_sampler import Sampler, Stage


class TinyTokenizer:
    """Reversible tokenizer that keeps boundaries and role names atomic."""

    pieces = ("<|im_start|>", "<|im_end|>", "<|endoftext|>", "assistant", "system", "user", "tool")
    eos_token_id = 130
    pattern = re.compile("|".join(map(re.escape, pieces)) + "|.", flags=re.DOTALL)

    def __len__(self):
        return 128 + len(self.pieces)

    def encode(self, text, *, add_special_tokens):
        assert not add_special_tokens
        return [ord(s) if len(s) == 1 else 128 + self.pieces.index(s)
                for s in self.pattern.findall(text)]

    def decode(self, ids, *, skip_special_tokens):
        assert not skip_special_tokens
        return "".join(chr(i) if i < 128 else self.pieces[i - 128] for i in ids)


def metadata(source, task_id):
    return dict(source=source, task_id=task_id, family="unit", skill="test", split="train")


def make_chat():
    messages = [
        {"role": "user", "content": "Compute a sum."},
        {"role": "assistant", "content": "add()", "loss": False},
        {"role": "tool", "content": "Missing arguments"},
        {"role": "assistant", "content": "add(2,3)"},
        {"role": "tool", "content": "5"},
        {"role": "assistant", "content": "5"},
    ]
    assisted = [dict(messages[0], content="Use both arguments. Compute a sum."), *messages[1:]]
    return messages, assisted


def test_failed_action_and_its_end_are_masked_in_both_variants():
    tok = TinyTokenizer()
    messages, assisted = make_chat()
    record = training.encode_chat(tok, messages, assisted_messages=assisted, tools="add",
                                  **metadata("chat", "x"))
    for episode, sample in ((record.base, record.item.base), (record.assisted, record.item.assisted)):
        kept = [t for t, active in zip(episode.ids, episode.mask, strict=True) if active]
        assert tok.decode(kept, skip_special_tokens=False) == "add(2,3)<|im_end|>5<|im_end|>"
        ((start, stop),) = episode.failed_spans
        assert tok.decode(episode.ids[start:stop], skip_special_tokens=False) == "add()<|im_end|>"
        assert not any(episode.mask[start:stop])
        assert sample.masked_actions == 1
        assert sample.masked_tokens == stop - start
        assert sample.targets == len(kept)
    assert record.item.digest != record.item.assisted_digest


def test_reject_context_injection_invalid_flags_and_altered_supervision():
    tok = TinyTokenizer()
    messages, assisted = make_chat()
    args = metadata("chat", "x")
    for content in ("<thought>hidden</thought>", "<|im_start|>assistant\nanswer<|im_end|>"):
        with pytest.raises(ValueError):
            training.encode_chat(tok, [dict(messages[0], content=content), *messages[1:]], **args)
    with pytest.raises(ValueError):
        training.encode_chat(tok, messages, **dict(args, split="dev"))
    with pytest.raises(ValueError):
        training.encode_chat(tok, [*messages[:-1], dict(messages[-1], loss=0)], **args)
    for index in (1, 2, 3, 5):
        changed = list(assisted)
        changed[index] = dict(changed[index], content="X")
        with pytest.raises(ValueError):
            training.encode_chat(tok, messages, assisted_messages=changed, **args)


def cpt(task_id, ids):
    tok = TinyTokenizer()
    return training.encode_cpt(tok, ids, eos_id=tok.eos_token_id, **metadata("doc", task_id))


def test_document_end_is_a_label_and_never_a_predictor():
    for bad in ([1, 2], [1, 130, 2, 130], [130], [-1, 130], [True, 130], [135, 130]):
        with pytest.raises(ValueError):
            cpt("bad", bad)
    records = {("doc", key): cpt(key, ids) for key, ids in (("a", [4, 7, 130]), ("b", [1, 130]))}
    stage = Stage("only", 1, {"doc": 1.0}, {"doc": 3})
    sampler = Sampler([r.item for r in records.values()], [stage], seed=8, micro_tokens=5,
                      fade_sources=(), percentages=(0,))
    plan = sampler.plan()
    (batch,) = training.pack_plan(plan, records)
    assert sorted(batch.lengths) == [2, 3]
    assert batch.labels.tolist().count(130) == 2
    assert batch.predictors.tolist() == [i != 130 for i in batch.ids.tolist()]
    assert batch.labels.tolist() == batch.ids[1:][batch.predictors[:-1]].tolist()
    altered = cpt("a", [4, 8, 130])
    for changed in (altered, replace(records["doc", "a"], base=altered.base)):
        with pytest.raises(ValueError):
            training.pack_plan(plan, {**records, ("doc", "a"): changed})


def cpu_forward(engine, batch):
    return engine(batch.ids[batch.predictors]), engine.weight


def cpu_ce(hidden, labels, weight, *, compute_accuracy):
    assert not compute_accuracy
    return F.cross_entropy(hidden @ weight.T, labels), 0


def test_step_matches_individual_targets_and_refused_gate_cannot_apply():
    tok = TinyTokenizer()
    messages, assisted = make_chat()
    chat = training.encode_chat(tok, messages, assisted_messages=assisted, **metadata("chat", "x"))
    doc = cpt("y", [7, 8, 130])
    records = {("chat", "x"): chat, ("doc", "y"): doc}
    weights = {"chat": 0.25, "doc": 0.75}
    stage = Stage("one", 2, weights, {"chat": chat.item.base.targets * 2, "doc": 4})
    sampler = Sampler([chat.item, doc.item], [stage], seed=5, micro_tokens=len(chat.assisted.ids),
                      fade_sources=("chat",), percentages=(100, 0))
    audit = ReplayAudit(tuple(weights), (1, 2))
    initial = torch.linspace(-1, 1, 135 * 3, dtype=torch.float64).reshape(135, 3)
    model = torch.nn.Embedding.from_pretrained(initial.clone(), freeze=False)
    opt = torch.optim.SGD(model.parameters(), lr=0.125)
    kwargs = dict(max_norm=0.07, forward_fn=cpu_forward, ce_fn=cpu_ce)
    first_plan = sampler.plan()
    assert len(first_plan.batches) == 3
    with pytest.raises(ValueError):
        training.train_step(model, opt, sampler, audit, records, check=lambda _: False, **kwargs)
    assert sampler.step == audit.step == 0
    assert sampler.plan() is first_plan
    assert torch.equal(model.weight, initial)

    reference = initial.clone().requires_grad_()
    # Each source draws its sole episode twice. Its independent mean is unchanged.
    total = 0
    for source, episode in (("chat", chat.assisted), ("doc", doc.base)):
        scores = []
        for p, active in enumerate(episode.mask):
            if active:
                logits = reference @ reference[episode.ids[p - 1]]
                scores.append(logits.logsumexp(0) - logits[episode.ids[p]])
        total += weights[source] * sum(scores) / len(scores)
    total.backward()
    norm = reference.grad.square().sum().sqrt().item()
    factor = min(1.0, kwargs["max_norm"] / (norm + 1e-6))
    expected = initial - 0.125 * reference.grad * factor
    result = training.train_step(model, opt, sampler, audit, records, check=lambda _: True, **kwargs)
    assert result["step"] == sampler.step == audit.step == 1
    assert result["plan_digest"] == first_plan.digest
    assert result["norm"] == pytest.approx(norm, abs=1e-12)
    assert result["clip"] == pytest.approx(factor, abs=1e-12)
    torch.testing.assert_close(model.weight, expected, atol=1e-12, rtol=0)
    assert result["windows"][1]["sources"]["chat"]["assisted"] == 2
    result = training.train_step(model, opt, sampler, audit, records, check=lambda _: True, **kwargs)
    assert result["windows"][1]["sources"]["chat"]["assisted"] == 0
    assert result["windows"][2]["sources"]["chat"]["masked_actions"] == 4


@pytest.mark.parametrize("fault", ["cleanup", "nonfinite", "optimizer"])
def test_failed_update_discards_gradients_and_keeps_reservation(fault):
    doc = cpt("x", [2, 4, 130])
    records = {("doc", "x"): doc}
    stage = Stage("a", 1, {"doc": 1.0}, {"doc": 4})
    sampler = Sampler([doc.item], [stage], seed=7, micro_tokens=3, fade_sources=(), percentages=(0,))
    audit = ReplayAudit(("doc",), (1,))
    model = torch.nn.Embedding.from_pretrained(torch.full((135, 2), 0.2), freeze=False)
    before = model.weight.detach().clone()
    planned = sampler.plan()
    calls = []

    class FailingSGD(torch.optim.SGD):
        def step(self):
            calls.append("step")
            return False

    class Stats:
        def reset_step_stats(self):
            if fault == "cleanup":
                raise RuntimeError("injected cleanup failure")

    def loss(hidden, labels, weight, *, compute_accuracy):
        calls.append("loss")
        mean, hits = cpu_ce(hidden, labels, weight, compute_accuracy=compute_accuracy)
        if fault == "nonfinite" and len(calls) == 2:
            return mean * float("nan"), hits
        return mean, hits

    model.sweep2_moe = Stats()
    optimizer = FailingSGD(model.parameters(), lr=0.1)
    with pytest.raises((RuntimeError, ValueError, FloatingPointError)):
        training.train_step(model, optimizer, sampler, audit, records, max_norm=1.0,
                            check=lambda _: True, forward_fn=cpu_forward, ce_fn=loss)
    assert calls == (["loss", "loss", "step"] if fault == "optimizer" else ["loss", "loss"])
    assert model.weight.grad is None and torch.equal(model.weight, before)
    assert sampler.step == audit.step == 0 and sampler.plan() is planned
