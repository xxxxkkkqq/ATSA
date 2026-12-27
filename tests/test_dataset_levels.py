# SPDX-License-Identifier: Apache-2.0

"""Regression tests for exposure attribution and self-reported task levels."""

from collections import Counter
from hashlib import blake2b

import pytest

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
