# SPDX-License-Identifier: Apache-2.0

"""Turn December's tool-free training examples into checked exact calculations."""

from collections import defaultdict
from contextlib import closing
from itertools import zip_longest
import json
from pathlib import Path

from src.rl_v3.envs import SharedRLToolResources, build_track_prompt_ids
from src.rl_v3.rollout import task_turn_tokens
from src.rl_v3.sandbox import is_bwrap_available
from src.rl_v3.targeted_replay import (
    PROGRAMMATIC_TEMPLATE, REPLAY_LIMIT, TargetedReplay, _transfer_template,
)
from src.rl_v3.tasks import TIER_FILES, load_admitted_manifest
from src.sft_loss_mask import IM_END
from tools import verified_rl_quantitative as quantitative
from tools.verified_rl_demos import _demonstration
from tools.verified_rl_science import science_demo


# Explain the model and the invariant checked by each executable CPT example.
_CHECKS = {
    ("rail", 1): "Subtract one kerf per gap before dividing. Reassemble the rail from the pieces "
                 "and gaps to check its length in mm.",
    ("dryer", 2): "Divide watt-minutes by 60 to get Wh. Check the session total against the "
                  "energy for continuous drying minus the saving during standby.",
    ("tank", 2): "Apply the second drain to the refilled tank. The liters withdrawn and the liters "
                 "left must sum to the starting volume plus the refill.",
    ("recorder", 3): "Count integer pairs under the bit budget. Check each channel count using "
                     "the largest allowed bit depth. A strict limit lowers the integer cap by one.",
    ("inspection", 2): "Filter the parts by the given condition to set the denominator. The favorable "
                       "parts in that group are precisely the parts from A needing rework.",
    ("dilution", 2): "Divide the conserved sugar mass by the target mass fraction. Check that the added "
                     "grams of water account for the entire drop in concentration.",
    ("springs", 1): "Opposite displacements double the link extension. Check the forces are opposite "
                    "and use F = -mω²x to obtain ω² in s^-2.",
    ("springs", 3): "The squared frequencies are eigenvalues of M⁻¹K. Their product is det(K)/det(M) "
                    "in s^-4. Expanding the determinant cancels the squared link stiffness.",
    ("poisson", 2): "The quadratic j(n-j) vanishes at both ends and gives 2 under the difference "
                    "operator. Scale it by half the load and substitute at every interior node.",
    ("poisson", 4): "The grid increment drops by f/n² at the source. Choose the initial increment "
                    "to hit the right boundary and verify the scaled difference at every node.",
    ("microstates", 1): "Add one labeled site at a time. Each excitation contributes one energy unit "
                        "and its internal multiplicity. Summing over energies must count all assignments.",
    ("microstates", 3): "For each site, shift the counts by each allowed energy and multiply by its "
                        "degeneracy. Check the unique ground state and the total over all energies.",
    ("walk_time", 2): "The mean wait for a move is the reciprocal of the probability of moving. "
                      "Multiply j(n-j) moves by this wait and check the recurrence in ticks.",
    ("walk_time", 4): "With upward probability p and downward probability q, the homogeneous terms "
                      "are 1 and (q/p)^j. Add -j/(p-q), fit the endpoints and check first-step conditioning.",
    ("triangle", 2): "Scale to the unit triangle. Integrating in y gives (1-x)^(b+1)/(b+1). Check "
                     "the binomial expansion against the factorial formula and restore the area scaling.",
    ("triangle", 4): "Scale both coordinates to a unit triangle. Check normalization by summing the "
                     "three barycentric coordinates, then integrate X² - 2XY + Y² with the original scales.",
}


def _select(release: Path, base: TargetedReplay):
    """Keep each example in its original pool and alternate question variants or science tiers."""
    load_admitted_manifest(release)
    checked = {r["instance"] for rows in base.pools.values() for r in rows if r.get("tool_checked")}
    prior = {}
    for pool in ("sft_quantitative", "cpt_quantitative", "sft_science", "cpt_science"):
        for row in base.pools[pool]:
            if not _transfer_template(pool, row) or row["instance"] in checked:
                continue
            if row["instance"] in prior:
                raise ValueError("ambiguous exact calculation source")
            prior[row["instance"]] = pool, row

    cells = defaultdict(lambda: defaultdict(list))
    for filename in TIER_FILES.values():
        with (release / "train" / filename).open() as stream:
            for task in map(json.loads, stream):
                original = prior.pop(task["task_id"], None)
                if original is None:
                    continue
                pool, row = original
                if (task["source_dataset"] != row["source"] or task["source_date"] != row["generated_on"]
                        or task["template_id"] != row["template_id"]):
                    raise ValueError(f"mismatched exact calculation source for {task['task_id']}")
                # The second field is the question variant for quantitative tasks and the tier for science.
                cell = task["source_id"].split(":")[1]
                cells[pool, task["template_id"]][cell].append(task)
    if prior:
        raise ValueError("missing exact calculation sources in the training split")

    selected = []
    for (pool, family), groups in cells.items():
        limit = 8 if pool.startswith("sft_") else 4
        pairs = zip_longest(*groups.values())
        tasks = [task for pair in pairs for task in pair if task is not None]
        if len(groups) != 2 or len(tasks) < limit:
            raise ValueError(f"insufficient tool-free examples for {pool} {family}")
        selected.extend((pool, task) for task in tasks[:limit])
    return selected


def _code(task: dict) -> str:
    """Rebuild code from bounded source parameters, never from stored Python or answer text."""
    if task["source_kind"] == "derived_science":
        return science_demo(task, use_tool=True)["code"]
    if task["source_kind"] != "derived_quantitative" or not quantitative.validate_quantitative(task):
        raise ValueError("invalid quantitative training example")
    # quantitative_demo omits the code for the tool-free member of a contrast pair.
    family, variant, *values = task["source_id"].split(":")
    _, solve, _ = quantitative._FAMILIES[family]
    _, _, _, _, code = solve(tuple(map(int, values)), variant == "1")
    return code


def _example(pool, task, tokenizer, resources):
    code = _code(task)
    value = task["ground_truth"]
    row = {"task_id": task["task_id"], "direct_answer": False, "code": code, "answer": rf"\boxed{{{value}}}"}
    # Run the same Python action and final verifier for both stages. The observation must equal value.
    episode = _demonstration(task, row, tokenizer, resources)
    ids, targets = episode.input_ids, episode.supervised_ranges
    limit = task_turn_tokens(task, REPLAY_LIMIT)
    end = tokenizer.convert_tokens_to_ids(IM_END)
    if (episode.num_tool_turns != 1 or len(targets) != 2
            or any(hi - lo > limit or ids[hi - 1] != end for lo, hi in targets)):
        raise ValueError("incomplete or overlong exact calculation")
    if ids[:targets[0][0]] != tuple(build_track_prompt_ids(tokenizer, task)):
        raise ValueError("exact calculation differs from the online prompt")
    if pool.startswith("sft_"):
        return ids, dict(direct_answer=False, supervised_ranges=targets, turn_limit=limit)

    family = task["source_id"].partition(":")[0]
    check = _CHECKS[family, task["difficulty_tier"]]
    document = f"{task['prompt']}\n\n{check}\n\n```python\n{code}\n```\n\nExact output\n{value}"
    ids = tokenizer.encode(document, add_special_tokens=False)
    if len(ids) + 1 > REPLAY_LIMIT or tokenizer.eos_token_id in ids:
        raise ValueError("expected a single complete exact calculation document")
    return ids + [tokenizer.eos_token_id], {}


def write_exact_tool_demos(release: Path, base: TargetedReplay, tokenizer, write) -> None:
    selected = _select(release, base)
    with closing(SharedRLToolResources(max_workers=1, knowledge_db_path=None)) as resources:
        if not is_bwrap_available(resources.python_bin):
            raise RuntimeError("exact calculations require the training sandbox")
        for pool, task in selected:
            ids, metadata = _example(pool, task, tokenizer, resources)
            kind = "exact_tool" if pool.startswith("sft_") else "exact_check_cpt"
            write(
                pool, task["source_dataset"], f"{kind}:{task['task_id']}", ids, instance=task["task_id"],
                template_id=task["template_id"], track=task["rl_track"], difficulty_tier=task["difficulty_tier"],
                original_source=task["source_dataset"], source_date=task["source_date"], generated_on="2026-12-26",
                authoring=PROGRAMMATIC_TEMPLATE, tool_checked=True, recovery_kind=kind, **metadata,
            )
