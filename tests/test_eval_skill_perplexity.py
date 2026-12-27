# SPDX-License-Identifier: Apache-2.0
"""Checks for the causal prompt-only panel using tiny synthetic documents."""

from hashlib import sha256
import json
import math
import sys
from types import SimpleNamespace
import unicodedata

import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import torch

from tools import eval_skill_perplexity as ppl


class ByteTokenizer:
    all_special_ids = ()

    def encode(self, text, *, add_special_tokens):
        assert not add_special_tokens
        return list(unicodedata.normalize("NFC", text).encode())

    def decode(self, ids, *, skip_special_tokens, clean_up_tokenization_spaces):
        assert not skip_special_tokens and not clean_up_tokenization_spaces
        return bytes(ids).decode()

    def convert_ids_to_tokens(self, index):
        return chr(index)


def test_nfc_and_partial_first_unicode_character():
    tok = ByteTokenizer()
    ids, meta = ppl.encode(tok, "hle", "key", "e\u0301?", "Math", False)
    assert ids == [195, 169, 63]
    assert meta["normalized"] and meta["first_bytes"] == 1
    assert meta["targets"] == meta["scored_bytes"] == 2
    assert "key" not in json.dumps(meta)
    with pytest.raises(ValueError, match="insufficient"):
        ppl.encode(tok, "code", "a", "x", "python", None)
    tok.decode = lambda *a, **k: "different"
    with pytest.raises(ValueError, match="Lossy"):
        ppl.encode(tok, "code", "b", "ab", "python", None)


def test_question_projection_and_revision_checks(tmp_path, monkeypatch):
    path = tmp_path / "data/test-00000-of-00001.parquet"
    path.parent.mkdir()
    pq.write_table(pa.table({
        "id": ["a", "b", "c", "d"], "question": ["one", "two", "three", "four"],
        "image": [None, b"", b"x", None], "category": ["Math", "Physics", "Engineering", "Other"],
        "extra": ["unused"] * 4,
    }), path)
    monkeypatch.setattr(ppl, "HLE_SHA", sha256(path.read_bytes()).hexdigest())
    revision = tmp_path / "revision.txt"
    revision.write_text(ppl.HLE_REVISION)
    assert list(ppl.hle_rows(tmp_path)) == [
        ("a", "one", "Math", False), ("b", "two", "Physics", False),
        ("c", "three", "Engineering", True),
    ]
    revision.write_text("other revision")
    with pytest.raises(ValueError, match="revision"):
        list(ppl.hle_rows(tmp_path))
    revision.write_text(ppl.HLE_REVISION)
    path.write_bytes(b"another export")
    with pytest.raises(ValueError, match="content"):
        list(ppl.hle_rows(tmp_path))


def test_prepared_prompt_filters(tmp_path):
    path = tmp_path / "tasks.jsonl"
    rows = [dict(task_id="a", subset="verina_advanced", difficulty="easy", prompt="proof"),
            dict(task_id="b", subset="lcb_v6", difficulty="hard", prompt="code")]
    path.write_text("".join(json.dumps(dict(r, ignored=[{"test": 32}])) + "\n" for r in rows))
    assert list(ppl.prepared_rows(path, "livecodebench_v5_v6")) == [("b", "code", "lcb_v6", None)]
    assert list(ppl.prepared_rows(path, "lean4_verina_2026")) == [
        ("a", "proof", "verina_advanced", None)
    ]
    assert len(list(ppl.prepared_rows(path, "matharena_2026"))) == 2


@pytest.mark.parametrize("length", [2, 4096, 4097, 4098, 6145, 6146, 13521])
def test_shift_and_boundary_coverage(length):
    ids = list(range(length))
    windows = list(ppl.windows(1, ids))
    assert [index for window in windows for index in window.targets] == ids[1:]
    for index, window in enumerate(windows):
        assert window.doc == 1
        last = window.targets[-1]
        assert window.inputs == ids[max(0, last - 4096):last]
        assert len(window.targets) <= (2048 if index else 4096)
        lengths, inputs, mask, targets = ppl.flatten([window])
        assert lengths == [len(window.inputs)]
        assert torch.equal(inputs[mask] + 1, targets)


def test_packed_cpu_projection_resets_and_omits_overlap(monkeypatch):
    monkeypatch.setattr(ppl, "CONTEXT", 4)
    monkeypatch.setattr(ppl, "STRIDE", 2)
    docs = [[0, 1, 2], [3, 0], [1, 0, 2, 1, 3, 3, 0, 2]]
    batches = list(ppl.batches(docs))
    assert [[w.doc for w in batch] for batch in batches] == [[0, 1], [2], [2], [2]]
    assert ppl.flatten(batches[0])[0] == [2, 1]
    weight = torch.arange(12).reshape(4, 3).float() / 10
    embed = SimpleNamespace(weight=weight)
    engine = SimpleNamespace(core=SimpleNamespace(embed_tokens=embed))
    engine.forward_packed = lambda packed, schedule, input_ids: weight[input_ids]

    def schedule(packed, mask, *, target_mask_cpu):
        assert sum(packed) == len(mask) and mask.tolist() == target_mask_cpu.tolist()
        return SimpleNamespace(loss_subindices=mask)

    monkeypatch.setattr(ppl.blocks, "build_packed_metadata", lambda lengths, device: lengths)
    monkeypatch.setattr(ppl.ce_loss, "build_sweep2_schedule", schedule)
    rows = [dict(targets=len(ids) - 1) for ids in docs]
    records = ppl.score(docs, rows, lambda batch: ppl.batch_nll(engine, batch))
    for ids, record in zip(docs, records, strict=True):
        expected = torch.nn.functional.cross_entropy(
            weight[ids[:-1]] @ weight.T, torch.tensor(ids[1:]), reduction="sum"
        )
        assert record["nll"] == pytest.approx(expected.item())


@pytest.mark.parametrize("losses", [[math.inf], [math.nan], [-0.1], [], [0.0, 0.0]])
def test_invalid_batch_output(losses):
    with pytest.raises((FloatingPointError, ValueError)):
        ppl.score([[5, 6]], [dict(targets=1)], lambda batch: losses)


@pytest.fixture
def panel():
    docs, rows = zip(*(ppl.encode(ByteTokenizer(), "hle", i, text, "Math", bool(i))
                       for i, text in enumerate(["ab", "cdef", "ghi"])), strict=True)
    return docs, rows, dict(first_target=1, append_eos=False, documents_sha256=ppl._digest(rows))


def identity(name):
    return dict(name=name, step=1, rollout_round=None, model_sha256=ppl._digest(name),
                manifest_sha256=ppl._digest([name]))


def report(panel, name, values):
    _, rows, protocol = panel
    records = [dict(row, nll=value) for row, value in zip(rows, values, strict=True)]
    return ppl.make_report(identity(name), protocol, records, complete=True)


def test_token_weighted_likelihood_and_paired_changes(panel):
    _, rows, protocol = panel
    before = report(panel, "first", [3.0, 2.0, 1.0])
    after = report(panel, "second", [1.0, 3.0, 1.0])
    changes = ppl.compare(before, after, protocol, rows)["deltas"]
    assert changes["hle/Math/text_only"]["before"]["targets"] == 1
    assert changes["hle/with_image"]["after"]["documents"] == 2
    group = changes["hle"]
    assert group["before"]["ppl"] == pytest.approx(math.e)
    assert group["after"]["bits_per_byte"] == pytest.approx(5 / (6 * math.log(2)))
    assert group["delta_log_ppl"] == pytest.approx(-1 / 6)
    assert group["ppl_ratio"] == pytest.approx(math.exp(-1 / 6))
    assert (group["lower"], group["higher"], group["equal"]) == (1, 1, 1)
    with pytest.raises(ValueError, match="different"):
        ppl.compare(before, before, protocol, rows)


@pytest.mark.parametrize("change", [dict(step=True), dict(rollout_round=-1), dict(name="step-22"),
                                    dict(manifest_sha256=""), dict(model_sha256=None)])
def test_identity_validation(change):
    with pytest.raises(ValueError):
        ppl.make_report({**identity("pilot"), **change}, {}, [], complete=False)


def test_rejects_resealed_inconsistent_reports(panel):
    _, rows, protocol = panel
    for field, key, value in [("protocol", "append_eos", 0), ("summary", "normalized", False),
                              ("records", "targets", True), ("records", "nll", -1.0),
                              ("records", "id_sha256", "other")]:
        changed = report(panel, "before", [1.0] * 3)
        changed = json.loads(json.dumps(changed))
        target = {"protocol": changed["protocol"], "summary": changed["summary"]["hle"],
                  "records": changed["records"][0]}[field]
        target[key] = value
        changed["records_sha256"] = ppl._digest(changed["records"])
        changed["protocol_sha256"] = ppl._digest(changed["protocol"])
        del changed["report_sha256"]
        changed["report_sha256"] = ppl._digest(changed)
        with pytest.raises(ValueError):
            ppl.validate_report(changed, protocol, rows)
    switched = report(panel, "before", [1.0] * 3)
    switched["checkpoint"] = identity("after")
    with pytest.raises(ValueError):
        ppl.validate_report(switched, protocol, rows)


def test_cli_preflight_no_dispatch_or_clobber(panel, tmp_path, monkeypatch):
    out = tmp_path / "dry.json"
    monkeypatch.setattr(ppl, "prepare", lambda *args: panel)
    monkeypatch.setattr(ppl, "checkpoint_identity", lambda path: identity(path.name))
    monkeypatch.setattr(ppl, "evaluate", lambda *args: pytest.fail("preflight ran model"))
    monkeypatch.setattr(sys, "argv", ["ppl", "--checkpoint", str(tmp_path / "pilot"),
                                      "--output", str(out), "--preflight"])
    ppl.main()
    result = json.loads(out.read_bytes())
    assert not result["complete"] and "ppl" not in result["summary"]["hle"]
    with pytest.raises(ValueError, match="Incomplete"):
        ppl.validate_report(result, panel[2], panel[1])
    with pytest.raises(FileExistsError):
        ppl.main()
