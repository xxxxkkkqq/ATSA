# SPDX-License-Identifier: Apache-2.0

"""Regression tests for exposure attribution and self-reported task levels."""

from collections import Counter
from copy import deepcopy
from hashlib import blake2b
import json
import sys

import pytest

from tools import audit_dataset_levels as audit
from tools.audit_dataset_levels import (
    exposure,
    first_row_weight,
    lean_structure,
    rl_level,
    sft_level,
    targeted_level,
)
from tools.verified_rl_science import science_tasks


def test_reference_rebuilt_before_accepting_science_level():
    task = next(
        row for row in science_tasks(21) if "density with respect to area" in row["prompt"]
    )
    assert rl_level(task)[0] == "L5"
    with pytest.raises(ValueError, match="science validation"):
        rl_level({**task, "ground_truth": "0"})


def test_long_lean_context_is_not_proof_evidence():
    row = {
        "domain": "lean4_formal",
        "messages": [
            {"role": "user", "content": "induction have exact " * 1000},
            {"role": "assistant", "content": "by_cases have exact rw", "loss": False},
            {"role": "assistant", "content": "rfl"},
        ],
    }
    assert sft_level(row)[0] == "L1"
    assert targeted_level({"recovery_kind": "model_check", "tool_checked": True}, {}) == "unknown"
    forged = {"recovery_kind": "model_check", "tool_checked": True, "failure_ranges": [[1, 4]]}
    assert targeted_level(forged, {}) == "unknown"


@pytest.mark.parametrize("noise", [
    '/- calc /- have -/ simp exact -/', '"induction obtain simp exact"',
    'r#"by_cases have simp exact"#', '«cases have exact apply»', '-- rcases have calc simp',
])
def test_lean_literals_and_comments_do_not_create_proof_structure(noise):
    assert lean_structure(f"{noise}\nrfl")[0] != "L4"
    assert lean_structure("/- unfinished by_cases have exact rw")[0] == "unknown"
    assert lean_structure("theorem x (n : Nat := by omega) : True := by rfl")[0] == "L1"
    assert lean_structure("induction n\nhave h := 1\nsimp\nexact h")[0] == "L4"


@pytest.mark.parametrize("branch", ["induction'", "cases'"])
def test_lean_primed_tactics_count_once_per_family(branch):
    proof = f"{branch} n with k\nhave h := 1\nrefine' ?_\nexact h"
    assert lean_structure(proof)[0] == "L4"
    assert lean_structure(proof.replace("refine' ?_", branch.rstrip("'") + " k"))[0] == "L3"


@pytest.mark.parametrize("noise", [
    "cases''", "cases'X", "my_induction'", "«induction'»", "-- cases'", '"induction\'"',
    "/- induction' /- cases' -/ -/",
])
def test_primed_text_outside_tactics_does_not_create_a_branch(noise):
    assert lean_structure(f"{noise}\nhave h := 1\nsimp\nexact h")[0] == "L3"


def test_lean_malformed_declaration_stays_unresolved():
    proof = "theorem theorem-task-22 (n : Nat) : True := by have h := True.intro\nexact h"
    assert lean_structure(proof) == ("unknown", "unresolved_declaration")


@pytest.mark.parametrize("proof", [
    "omega",
    "simp_all []",
    "simp [h', -- ]\n  f [[1], [2]], /- ] /- [ -/ -/ «a]»]",
    "linarith [h ']', f r#\"[\"#]",
])
def test_single_lean_tactic_allows_one_nested_argument_list(proof):
    assert lean_structure(proof) == ("L2", "single_tactic")


@pytest.mark.parametrize("proof", ["simp [h] [k]", "simp [[h]", "simp [h]]", "simp' [h]"])
def test_malformed_or_unrecognized_lean_tactic_stays_unresolved(proof):
    assert lean_structure(proof)[0] == "unknown"


def test_lean_simp_arguments_do_not_swallow_later_tactics():
    assert lean_structure("simp [h]\nrw [k]") == ("L3", "combined_tactics")
    proof = "simp [h]\nobtain ⟨n, hn⟩ := hx\nby_cases h' : n = 0\n· rw [h']\n· rw [hn]"
    assert lean_structure(proof) == ("L4", "case_or_calculation_with_intermediate_claims")


def test_filtered_sft_recomputes_structure_after_failed_actions_are_masked():
    row = {"domain": "tools", "messages": [
        {"role": "assistant", "content": "<tool_call>edit_file"},
        {"role": "tool", "content": "Traceback (most recent call last):"},
        {"role": "assistant", "content": "<tool_call>pytest"},
        {"role": "assistant", "content": "Done"},
    ]}
    assert sft_level(row)[0] == "L4"
    assert sft_level(row, masked_turns=[0])[0] == "unknown"


@pytest.mark.parametrize("sizes", [(4,), (3, 7), (12, 27, 9, 81)])
def test_seek_sampling_matches_all_byte_positions(tmp_path, sizes):
    path = tmp_path / "rows"
    path.write_bytes(b"".join(bytes([i]) * (width - 1) + b"\n" for i, width in enumerate(sizes)))
    counts = Counter()
    with path.open("rb") as stream:
        for offset in range(sum(sizes) - 1):
            stream.seek(offset)
            if offset:
                stream.readline()
            row = stream.readline()
            counts[row[0] if row else 0] += 1
    assert counts[0] == first_row_weight(path)
    for i in range(1, len(sizes)):
        assert counts[i] == sizes[i - 1] - (i == 1)


def test_practice_subtracted_before_bounds_and_online_evidence_separate():
    tasks = {"one": ("shared", "L4", "math_tir", "a"), "two": ("shared", "L2", "math_tir", "b")}
    sample = dict(groups=1, episodes=6, correct=2, effective_groups=1, policy_tokens=120)
    row = {
        "updated": 1,
        "total_groups": 2,
        "by_source": {"shared": {k: v * 2 for k, v in sample.items()}},
        "curriculum": {"practice": [{**sample, "task_id": "one", "template_id": "a"}]},
        "online_replay": {
            "draws": [
                {
                    "task_hash": blake2b(b"two", digest_size=8).hexdigest(),
                    "family": "b",
                    "track": "math_tir",
                    "targets": 90,
                }
            ]
        },
    }
    result = exposure([row], tasks)
    assert result["l4_l6_proxy_lower"] == sample
    assert result["l4_l6_proxy_upper"]["groups"] == 2
    assert result["online_targets"] == {"L2": 90}
    assert result["distinct_identified_tasks"] == 1
    assert result["counts"]["unspecified_schedule_groups"] == 1
    assert result["distinct_practice_tasks"] == 0
    row["curriculum"]["practice"][0]["groups"] = 3
    with pytest.raises(ValueError, match="Unmatched"):
        exposure([row], tasks)


def test_identified_groups_are_distinct_from_scheduled_practice_and_all_high_sources():
    tasks = {"a": ("source", "L4", "math_tir", "f"), "b": ("source", "L5", "math_tir", "g")}
    sample = dict(groups=1, episodes=6, correct=2, effective_groups=1, policy_tokens=120)
    row = {"updated": 1, "total_groups": 3, "by_source": {"source": {k: v * 3 for k, v in sample.items()}},
           "curriculum": {"practice": [dict(sample, scheduled=False, task_id="a", template_id="f"),
                                       dict(sample, scheduled=True, task_id="b", template_id="g")]},
           "targeted_replay": {"sft_math": {"examples": 3}}}
    result = exposure([row], tasks)
    assert result["distinct_identified_tasks"] == 2 and result["distinct_practice_tasks"] == 1
    assert result["scheduled_practice_by_level"] == {"L5": sample}
    assert result["l4_l6_proxy_lower"] == result["l4_l6_proxy_upper"] == row["by_source"]["source"]
    assert result["targeted_logged_batches"] == {"unindexed": 1}


@pytest.fixture
def replay_window():
    # Use the real draw schedule with small in-memory pools and no tokenizer or model.
    replay = object.__new__(audit.TargetedReplay)
    replay.content_sha256 = "a" * 64
    replay.max_failure_tokens = 256
    replay.has_transfer = False
    replay.draws = 0
    replay.cursors = {"sft_math": 0, "cpt_math": 0}
    sft = {"tokens": 10, "supervised_ranges": [[2, 5]], "source": "sft"}
    replay.pools = {"sft_math": [sft, sft, sft], "cpt_math": [{"tokens": 8, "source": "cpt"}]}
    replay.excluded_indices = {"sft_math": {1}, "cpt_math": set()}
    common = dict(
        content_sha256=replay.content_sha256, max_failure_tokens=256, draw=13,
        successors_sha256="d" * 64, cursor_before=0, cursor_after=0,
    )
    row = {
        "rollout_round": 10, "step": 7, "updated": 1, "replay_only_update": 0,
        "total_groups": 0, "by_source": {}, "curriculum": {}, "sft_ce": 0.5, "cpt_ce": 0.3,
        "general_replay_filter": {"content_sha256": "b" * 64, "used": False},
        "targeted_replay": {
            "sft_math": dict(common, examples=2, tokens=20, targets=6, indices=[0, 2], sources=["sft"],
                             skipped_indices=[1], visited_indices=[0, 1, 2]),
            "cpt_math": dict(common, examples=1, tokens=8, targets=7, indices=[0], sources=["cpt"],
                             skipped_indices=[]),
        },
    }
    return row, dict(filter_sha256="b" * 64, replay=replay)


@pytest.mark.parametrize("changes", [
    {"content_sha256": "c" * 64}, {"max_failure_tokens": 255}, {"max_failure_tokens": 256.0},
    {"indices": None}, {"indices": [0]}, {"indices": [0, 0]}, {"indices": [0, 1]},
    {"indices": [0, 3]}, {"indices": [-1, 0]}, {"indices": [False, 2]}, {"indices": [0, 2.0]},
    {"examples": 2.0}, {"tokens": 21}, {"targets": 5},
    {"cursor_before": 1}, {"cursor_after": 4}, {"cursor_after": False},
    {"skipped_indices": []}, {"visited_indices": [0, 1, 1, 2]},
])
def test_damaged_targeted_replay_is_rejected(replay_window, changes):
    row, binding = replay_window
    row["targeted_replay"]["sft_math"].update(changes)
    with pytest.raises(ValueError, match="sft_math at round 10"):
        exposure([row], {}, **binding)


@pytest.mark.parametrize("missing", ["sft_math", "cpt_math"])
def test_one_pool_cannot_stand_in_for_a_complete_draw(replay_window, missing):
    row, binding = replay_window
    del row["targeted_replay"][missing]
    with pytest.raises(ValueError, match="pool pairing"):
        exposure([row], {}, **binding)


def test_in_range_cursor_must_still_permit_a_single_cycle(replay_window):
    row, binding = replay_window
    row["targeted_replay"]["sft_math"]["cursor_after"] = 2
    with pytest.raises(ValueError, match="multiple replay predecessors"):
        exposure([row], {}, **binding)


def test_draw_order_and_pool_cursors_span_intervening_draws(replay_window):
    row, binding = replay_window
    replay = binding["replay"]
    rows = [deepcopy(row) for _ in range(5)]
    for offset, rec in enumerate(rows):
        rec["rollout_round"] += offset
        rec["step"] += offset
        if offset % 2:
            rec["targeted_replay"] = {}
            rec["general_replay_filter"]["used"] = True
        for batch in rec["targeted_replay"].values():
            batch["draw"] += offset
    middle = rows[2]["targeted_replay"]
    for source, name in (("sft_math", "sft_retry"), ("cpt_math", "cpt_patch")):
        replay.pools[name] = replay.pools[source]
        replay.excluded_indices[name] = replay.excluded_indices[source]
        middle[name] = middle.pop(source)
    assert exposure(rows, {}, **binding)["targeted_logged_batches"] == {"indexed": 6}
    final = rows[-1]["targeted_replay"]["sft_math"]
    final.update(cursor_before=2, cursor_after=2, visited_indices=[2, 0, 1], indices=[2, 0])
    # Rotating a complete cycle is valid on its own, but breaks the earlier cursor.
    assert exposure(rows[-1:], {}, **binding)["targeted_logged_batches"] == {"indexed": 2}
    with pytest.raises(ValueError, match="discontinuous cursor"):
        exposure(rows, {}, **binding)
    assert replay.draws == 0 and replay.cursors == {"sft_math": 0, "cpt_math": 0}


def test_sparse_draws_use_the_logged_schedule_and_local_cursors(replay_window):
    row, binding = replay_window
    replay = binding["replay"]
    replay.has_transfer = True
    replay.all_wrong = {"science": 0}
    idle = dict(row, rollout_round=11, updated=0)
    del idle["targeted_replay"], idle["sft_ce"], idle["cpt_ce"]
    first = dict(row, targeted_replay={},
                 general_replay_filter=dict(row["general_replay_filter"], used=True))
    # Draw 17 is adaptive, and the trigger is absent from metrics. Both topics are legal.
    adaptive = deepcopy(row)
    adaptive.update(rollout_round=12, updated=0, replay_only_update=1)
    for batch in adaptive["targeted_replay"].values():
        batch["draw"] = 17
    for subset in ([adaptive], [first, idle, adaptive]):
        assert exposure(subset, {}, **binding)["targeted_logged_batches"] == {"indexed": 2}
    for prefix in ("sft", "cpt"):
        name = f"{prefix}_science"
        source = f"{prefix}_math"
        replay.pools[name] = replay.pools[source]
        replay.excluded_indices[name] = replay.excluded_indices[source]
        adaptive["targeted_replay"][name] = adaptive["targeted_replay"].pop(source)
    result = exposure([adaptive], {}, **binding)
    assert result["targeted_examples_by_pool"] == {"sft_science": 2, "cpt_science": 1}
    assert replay.draws == 0 and replay.cursors == {"sft_math": 0, "cpt_math": 0}


@pytest.mark.parametrize("changes", [
    {"tokens": []}, {"targets": []}, {"tokens": 0}, {"targets": 0},
    {"tokens": 4097}, {"targets": 1.0}, {"tokens": True}, {"targets": False},
    {"tokens": 4, "targets": 3}, {"kinds": {"retry": True}}, {"kinds": {"retry": 3}},
])
def test_legacy_optional_counts_must_be_valid_when_present(replay_window, changes):
    row, binding = replay_window
    del row["general_replay_filter"]
    row["targeted_replay"] = {"sft_math": dict(examples=2, **changes)}
    with pytest.raises(ValueError, match="legacy replay"):
        exposure([row], {}, allow_legacy=True, **binding)


def test_legacy_cpt_target_count_excludes_one_token_per_document(replay_window):
    row, binding = replay_window
    del row["general_replay_filter"]
    sft = dict(examples=2, tokens=20, targets=6, kinds={"retry": 1})
    cpt = dict(examples=2, tokens=16, targets=14)
    row["targeted_replay"] = {"sft_math": sft, "cpt_math": cpt}
    result = exposure([row], {}, allow_legacy=True, **binding)
    assert result["targeted_logged_batches"] == {"unindexed": 2}
    cpt["targets"] = 13
    with pytest.raises(ValueError, match="legacy replay counts in cpt_math"):
        exposure([row], {}, allow_legacy=True, **binding)


def test_filter_usage_distinguishes_general_targeted_and_idle_rounds(replay_window):
    row, binding = replay_window
    general = row["general_replay_filter"]
    for value in (True, 0, None):
        general["used"] = value
        with pytest.raises(ValueError, match="usage mismatch"):
            exposure([row], {}, **binding)
    general["used"] = False
    row["targeted_replay"] = {}
    with pytest.raises(ValueError, match="usage mismatch"):
        exposure([row], {}, **binding)
    general["used"] = True
    assert exposure([row], {}, **binding)["replay_binding"]["targeted_replay"] == "no_batches"
    general["used"] = False
    row["updated"] = 0
    del row["sft_ce"], row["cpt_ce"], row["targeted_replay"]
    assert exposure([row], {}, **binding)["replay_binding"]["targeted_replay"] == "no_batches"


def test_consecutive_general_draws_fail_before_any_indexed_batch(replay_window):
    row, binding = replay_window
    general = dict(row, targeted_replay={},
                   general_replay_filter=dict(row["general_replay_filter"], used=True))
    idle = dict(row, rollout_round=11, updated=0)
    del idle["targeted_replay"], idle["sft_ce"], idle["cpt_ce"]
    assert exposure([general, idle], {}, **binding)["replay_binding"]["targeted_replay"] == "no_batches"
    for prefix in ([general], [general, idle]):
        last = dict(general, rollout_round=10 + len(prefix), step=8)
        with pytest.raises(ValueError, match="Consecutive general replay draws"):
            exposure([*prefix, last], {}, **binding)


@pytest.mark.parametrize("general", [False, True])
@pytest.mark.parametrize("field", ["sft_ce", "cpt_ce"])
def test_versioned_draws_require_finite_nonnegative_losses(replay_window, general, field):
    row, binding = replay_window
    if general:
        row["targeted_replay"] = {}
        row["general_replay_filter"]["used"] = True
    del row[field]
    with pytest.raises(ValueError, match=field):
        exposure([row], {}, **binding)
    for value in (None, True, "0", [], -0.1, float("inf"), float("nan"), 10**400):
        row[field] = value
        with pytest.raises(ValueError, match=field):
            exposure([row], {}, **binding)
    row[field] = 0
    assert exposure([row], {}, **binding)["counts"]["rounds"] == 1


def test_missing_draw_and_idle_round_cannot_be_interchanged(replay_window):
    row, binding = replay_window
    del row["targeted_replay"], row["sft_ce"], row["cpt_ce"]
    with pytest.raises(ValueError, match="Inconsistent replay draw"):
        exposure([row], {}, **binding)
    row["updated"] = 0
    assert exposure([row], {}, **binding)["counts"]["updates"] == 0
    row["cpt_ce"] = 1.0
    with pytest.raises(ValueError, match="Unexpected cpt_ce"):
        exposure([row], {}, **binding)


def test_only_fully_unversioned_legacy_windows_can_be_unbound(replay_window):
    row, binding = replay_window
    legacy = dict(row, rollout_round=9, targeted_replay={"sft_math": {"examples": 2}})
    del legacy["general_replay_filter"], legacy["sft_ce"], legacy["cpt_ce"]
    with pytest.raises(ValueError, match="Missing general replay filter"):
        exposure([legacy], {}, **binding)
    binding["allow_legacy"] = True
    result = exposure([legacy], {}, **binding)
    assert result["replay_binding"] == {
        "general_filter": "unbound_legacy", "targeted_replay": "unbound_legacy",
    }
    with pytest.raises(ValueError, match="Mixed legacy"):
        exposure([legacy, row], {}, **binding)
    for field in ("indices", "content_sha256", "max_failure_tokens"):
        batch = row["targeted_replay"]["sft_math"]
        value = batch.pop(field)
        with pytest.raises(ValueError, match="sft_math at round 10"):
            exposure([row], {}, **binding)
        batch[field] = value
        legacy["targeted_replay"]["sft_math"] = {"examples": 2, field: value}
        with pytest.raises(ValueError, match="without filter"):
            exposure([legacy], {}, **binding)
    row["general_replay_filter"] = None
    with pytest.raises(ValueError, match="filter mismatch"):
        exposure([row], {}, **binding)


def test_cli_binds_filter_on_targeted_draws_only_inside_window(tmp_path, replay_window, monkeypatch):
    row, binding = replay_window
    previous = dict(row, rollout_round=9, step=6, targeted_replay={},
                    general_replay_filter={"content_sha256": "c" * 64, "used": True})
    metrics = tmp_path / "metrics.jsonl"
    metrics.write_text("".join(json.dumps(rec) + "\n" for rec in (previous, row)))
    out = tmp_path / "out"
    (tmp_path / "manifest.json").write_bytes(b"{}")
    digest = audit.file_sha256(tmp_path / "manifest.json")
    replay = binding["replay"]
    refs = {"v7": {"manifest_sha256": digest}, "r14": {"content_sha256": replay.content_sha256}}
    manifest = {"content_sha256": "c" * 64, "references": {"sources": refs},
                "inputs": {"sft": {"manifest.json": digest}}}
    monkeypatch.setattr(audit, "read_filter", lambda path: (manifest, {}))
    monkeypatch.setattr(audit, "TargetedReplay", lambda *args, **kwargs: replay)
    monkeypatch.setattr(audit, "rl_inventory", lambda path: ({"advanced_math": {}}, {}))
    monkeypatch.setattr(audit, "targeted_inventory", lambda *args, **kwargs: {})
    monkeypatch.setattr(audit, "sft_summary", lambda *args: {})
    argv = ["levels", "--metrics", str(metrics), "--start-round", "10", "--end-round", "10",
            "--out-dir", str(out)]
    for option in ("rl", "targeted-replay", "sft", "filter", "cache"):
        argv.extend([f"--{option}-dir", str(tmp_path)])
    monkeypatch.setattr(sys, "argv", argv)
    with pytest.raises(ValueError, match="filter mismatch at round 10"):
        audit.main()
    assert not out.exists()
    manifest["content_sha256"] = binding["filter_sha256"]
    audit.main()
    report = json.loads((out / "summary.json").read_bytes())["exposure"]
    assert report["targeted_logged_batches"] == {"indexed": 2}
    assert report["replay_binding"] == {"general_filter": "matched", "targeted_replay": "matched"}
