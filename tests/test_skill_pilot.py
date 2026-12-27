# SPDX-License-Identifier: Apache-2.0
"""CPU checks for isolated practice, actual per-source scaling and intact replay."""

from dataclasses import replace
import json
import math
import random
import re
from types import SimpleNamespace

import pytest
from safetensors.torch import save_file
import torch
import torch.nn.functional as F

from tools import eval_skill_pilot as evaluation
from tools import train_skill_pilot as pilot


class Tokenizer:
    eos_token_id = 248044
    special = {"<|im_start|>": 248045, "<|im_end|>": 248046, "assistant": 128, "user": 129}
    strings = {v: k for k, v in special.items()}

    def __len__(self):
        return 248077

    def encode(self, text, *, add_special_tokens):
        assert not add_special_tokens
        parts = re.split(r"(<\|im_start\|>|<\|im_end\|>|assistant|user)", text)
        return [t for p in parts for t in ([self.special[p]] if p in self.special else map(ord, p))]

    def decode(self, ids, *, skip_special_tokens):
        assert not skip_special_tokens
        return "".join(self.strings.get(t, chr(t)) for t in ids)


def practice_row(i, split="train"):
    return dict(split=split, task_id=str(i), prompt=f"Double {i}.", answer=str(2 * i),
                hint="Add the number to itself." if split == "train" else "",
                level="L1", module="arithmetic", template_id="scale", pair_id=None, variant=None)


def example(name, source, ids):
    return pilot.Example(name, source, ids, (False,) + (True,) * (len(ids) - 1), len(ids))


def test_pair_preserves_answers_and_omits_rule_loss():
    tok = Tokenizer()
    direct, assisted = pilot.encode_pair(practice_row(19), tok)
    assert direct.budget == assisted.budget == len(assisted.ids) > len(direct.ids)
    for ex in (direct, assisted):
        text = tok.decode(ex.ids, skip_special_tokens=False)
        assert ("Rule:" in text) == ex.assisted
        selected = pilot.pack([ex]).labels.tolist()
        assert tok.decode(selected, skip_special_tokens=False) == "38<|im_end|>"
    with pytest.raises(ValueError, match="training split"):
        pilot.encode_pair(practice_row(2, "eval"), tok)


def test_paired_schedule_and_three_phase_rule_withdrawal(tmp_path, monkeypatch):
    manifest = {"metadata": {"general_replay_filter": {"content_sha256": "hash"}}}
    (tmp_path / "manifest.json").write_text(json.dumps(manifest))
    rows = [practice_row(i) for i in range(12)]
    replay = [example(f"{s}{i}", s, (1, i, 3)) for s in pilot.SOURCES[1:] for i in range(16)]
    validation = [example(f"v{s}", s, (1, 2, 0)) for s in pilot.RETENTION]
    monkeypatch.setattr(pilot.practice, "read_practice", lambda *args: rows)
    monkeypatch.setattr(pilot, "replay_data", lambda *args: (replay, validation))
    args = SimpleNamespace(checkpoint=tmp_path, practice_dir=tmp_path, replay_dir=tmp_path,
                           arm="direct", shares=pilot.DEFAULT_PERCENTAGES, seed=1, epochs=3,
                           per_step=4, overfit_steps=17, micro_tokens=400)
    first, _, plan, direct = pilot.prepare(args, Tokenizer())
    args.arm = "fade"
    second, _, assisted, fade = pilot.prepare(args, Tokenizer())
    assert direct["steps"] == fade["steps"] == 9
    assert direct["paired_sha256"] == fade["paired_sha256"]
    assert direct["plan_sha256"] != fade["plan_sha256"]
    assert not any(step["assisted"] for step in plan)
    assert [len(s["assisted"]) for s in assisted] == [4] * 3 + [2] * 3 + [0] * 3
    assert fade["exposure"]["math_tool"]["episodes"] == 16
    for left, right in zip(first, second, strict=True):
        for a, b in zip(left, right, strict=True):
            assert a.tasks == b.tasks and torch.equal(a.labels, b.labels)
    for name, fraction in fade["source_shares"].items():
        count = fade["exposure"][name]["targets"]
        assert count * fade["coefficient_per_target"][name] == pytest.approx(9 * fraction)
    args.arm = "overfit"
    _, _, plan, report = pilot.prepare(args, Tokenizer())
    assert len(plan) == 17 and report["validation"]["practice"]["episodes"] == 2
    assert report["source_shares"] == {"practice": 1}


@pytest.mark.parametrize("percentages", [(70, 30), (60, 10, 20, 5, 5, 0),
                                         (60, 10, 15, 10, 3, 3), (60, 15, 15, 10, math.nan, 1)])
def test_invalid_source_shares(percentages):
    with pytest.raises(ValueError):
        pilot.loss_shares(percentages)


def test_replay_masks_and_microbatch_limits():
    row = dict(source="cpt", task_id="doc", input_ids=[9, 1, 2, 248044],
               target_mask=[False, True, True, True])
    record = pilot.replay_example(row, Tokenizer())
    for change in (dict(input_ids=[9, 248044, 2, 248044]), dict(input_ids=[9, 1, 2, 8]),
                   dict(input_ids=[9, 248068, 2, 248044]), dict(target_mask=[False, True, True, False]),
                   dict(source="unknown"), dict(target_mask=[False, 1, True, True])):
        with pytest.raises(ValueError):
            pilot.replay_example({**row, **change}, Tokenizer())
    with pytest.raises(ValueError, match="exceeds"):
        list(pilot.microbatches([record], 3))
    with pytest.raises(ValueError, match="mask"):
        pilot.pack([replace(record, mask=(True,) * 4)])
    with pytest.raises(ValueError, match="Insufficient"):
        pilot.choose_replay([record], 8, random.Random(1))
    batch = pilot.pack([record, record])
    assert batch.predictors.tolist() == [True, True, True, False] * 2
    assert batch.spans == [("cpt", 6)]


@pytest.mark.parametrize("limit", [5, 9, 64])
@pytest.mark.parametrize("magnification", [0.1, 10.0])
def test_actual_accumulated_update_with_source_slices_and_clipping(monkeypatch, limit, magnification):
    model = torch.nn.Embedding(7, 7, _weight=torch.zeros(7, 7, dtype=torch.float64))
    model.sweep2_moe = SimpleNamespace(reset_step_stats=lambda: None)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.125)
    optimizer.param_groups[0]["lr"] = torch.tensor(0.125)
    pilot._set_optimizer_lr_scale(optimizer, [0.125], 0.5)
    calls = []

    def fake_forward(engine, batch):
        return magnification * engine(batch.ids[batch.predictors]), batch.labels, None

    def head(logits, labels, weight, *, compute_accuracy):
        calls.extend(labels.tolist())
        return F.cross_entropy(logits, labels), 0

    monkeypatch.setattr(pilot, "forward", fake_forward)
    monkeypatch.setattr(pilot, "sharded_tied_ce_loss", head)
    rows = [example("one", "practice", (2, 3, 1)), example("two", "code", (5, 4, 3, 2, 1)),
            example("three", "practice", (3, 4))]
    scales = {"practice": 0.6 / 3, "code": 0.4 / 4}
    ce, norm, clip, sources = pilot.train_step(
        model, optimizer, list(pilot.microbatches(rows, limit)), scales, pilot.exposure(rows)
    )
    assert calls == [3, 1, 4, 3, 2, 1, 4]
    assert sources["code"]["coefficient"] == pytest.approx(0.4)
    assert sources["practice"]["weighted_ce"] == pytest.approx(0.6 * math.log(7))
    assert ce == pytest.approx(math.log(7))
    # At zero logits each target's gradient is a uniform distribution minus one hot.
    expected = torch.zeros_like(model.weight)
    for row in rows:
        for previous, actual in zip(row.ids[:-1], row.ids[1:], strict=True):
            expected[previous] += magnification * scales[row.source] / 7
            expected[previous, actual] -= magnification * scales[row.source]
    assert norm == pytest.approx(float(expected.norm()))
    assert clip == pytest.approx(min(1.0, 1.0 / (norm + 1e-6)))
    assert torch.allclose(model.weight, -0.0625 * clip * expected, atol=1e-10, rtol=1e-10)


def test_training_summary_checks_objective_and_records_lr_clip_mass():
    entries = [dict(ce=1.5, lr_scale=0.5, clip_scale=0.5,
                    sources={"practice": dict(targets=3, ce=1, coefficient=1.5, weighted_ce=1.5)}),
               dict(ce=1, lr_scale=1.0, clip_scale=1.0,
                    sources={"code": dict(targets=4, ce=2, coefficient=0.5, weighted_ce=1)})]
    report = dict(steps=2, source_shares={"practice": 0.75, "code": 0.25},
                  exposure={"practice": dict(targets=3), "code": dict(targets=4)})
    result = pilot.summarize_training(entries, report)
    assert result["mean_weighted_ce"] == 1.25 and result["clipped_steps"] == 1
    assert result["by_source"]["code"]["lr_clip_share"] == pytest.approx(0.5 / 0.875)
    entries[0]["ce"] += 1
    with pytest.raises(ValueError, match="CE totals"):
        pilot.summarize_training(entries, report)
    report["exposure"]["code"]["targets"] += 1
    with pytest.raises(ValueError, match="target count"):
        pilot.summarize_training(entries, report)


def test_export_preserves_frozen_and_bridge_tensors(tmp_path):
    bridge = tmp_path / "bridge"
    bridge.mkdir()
    save_file({f"vision.p{i}": torch.tensor([i]) for i in range(28)}, str(bridge / "model.safetensors"))
    model = torch.nn.Module()
    for i in range(386):
        model.register_parameter(f"p{i}", torch.nn.Parameter(torch.tensor([float(i)]), requires_grad=i > 0))
    parent = tmp_path / "parent"
    pilot._export_414_safetensors(model, parent, step=4000, bridge_parent=bridge)
    args = SimpleNamespace(checkpoint=parent, output=tmp_path / "pilot", arm="direct")
    report = dict(steps=144, protocol_sha256="a", plan_sha256="b")
    identity = pilot.checkpoint_identity(parent)
    model.p1.detach().add_(1)
    pilot.export(model, args.output, args, identity, report)
    assert report["checkpoint"] == pilot.checkpoint_identity(args.output)
    assert report["frozen_language"] == ["engine.p0"] and report["changed_tensors"] == 1
    model.p0.detach().add_(1)
    with pytest.raises(ValueError, match="Frozen weight"):
        pilot.export(model, tmp_path / "mutated", args, identity, report)


def test_unaided_evaluation_uses_strict_heldout_rows(tmp_path, monkeypatch):
    for name in ("tokenizer.json", "manifest.json", "eval.jsonl"):
        (tmp_path / name).write_text("{}")
    monkeypatch.setattr(evaluation.runtime, "DONOR_DIR", tmp_path)
    rows = [practice_row(i, "eval") for i in (13, 23)]
    monkeypatch.setattr(evaluation.practice, "read_practice", lambda *args: rows)
    tok = Tokenizer()
    _, prompts, protocol = evaluation.prepare(tmp_path, tok)
    assert protocol["draws"] == 1 and not protocol["tools"] and not protocol["assisted"]
    assert tok.decode(prompts[0], skip_special_tokens=False) == evaluation.serialize_prompt(
        f"Double 13.\n\n{evaluation.exam.INSTRUCTION}"
    )
    records = [evaluation.exam.record(tok, row, p, [*map(ord, row["answer"]), 248046], protocol)
               for row, p in zip(rows, prompts, strict=True)]
    assert evaluation.exam.summarize(records)["overall"]["correct"] == 2
    rows[1]["hint"] = "answer provided"
    with pytest.raises(ValueError, match="held-out"):
        evaluation.prepare(tmp_path, tok)
