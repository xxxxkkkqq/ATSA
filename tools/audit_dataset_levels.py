# SPDX-License-Identifier: Apache-2.0

"""Measure task structure, 4096-token eligibility and observed Unified RL exposure.

L1 direct, L2 one standard method, L3 routine multi-step, L4 linked constraints
or modeling. L5 and L6 cover cross-method solutions, repairs or multi-stage
synthesis. Structural labels are proxies, including replay and proof structure.
No online samples, answers or held-out text are exported.
"""

from __future__ import annotations

import argparse
import ast
from collections import Counter, defaultdict
from copy import copy
import gzip
from hashlib import blake2b, sha256
import json
from pathlib import Path
import re
import struct
import sys
from tempfile import TemporaryDirectory
import warnings

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.rl_v3.general_replay import BUCKETS, canonical, file_sha256
from src.rl_v3.targeted_replay import REPLAY_LIMIT, TargetedReplay
from src.rl_v3.tasks import TIER_FILES, load_admitted_manifest
from src.rlvr_verifiers import _lean_declarations, _lean_tokens
from tools.analyze_replay_exposure import _audit_indices, _check_pair, _check_partial_cycle, _window
from tools.build_verified_rl_tasks import generated_task
from tools.verified_rl_graph import validate_graph
from tools.verified_rl_quantitative import validate_quantitative
from tools.verified_rl_science import validate_science


UNKNOWN = "unknown"
HIGH = {"L4", "L5", "L6"}
HEADER = struct.Struct("<QIII32s")
FIELDS = ("groups", "episodes", "correct", "effective_groups", "policy_tokens")
# These Lean and Mathlib tactics contribute to the same structural families
# as their unprimed variants. Other apostrophes are part of identifiers.
LEAN_TACTIC_ALIASES = {"induction'": "induction", "cases'": "cases", "refine'": "refine"}


def python_structure(source: str, tests: str = "") -> tuple[str, str]:
    """Classify reference implementations only. Parse, never import or run data."""
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", SyntaxWarning)
            tree = ast.parse(source)
    except (SyntaxError, ValueError, RecursionError):
        return UNKNOWN, "unparsed_python"
    nodes = list(ast.walk(tree))
    loops = sum(isinstance(n, (ast.For, ast.While, ast.comprehension)) for n in nodes)
    branches = sum(isinstance(n, (ast.If, ast.IfExp)) for n in nodes)
    calls = {n.func.id for n in nodes if isinstance(n, ast.Call) and isinstance(n.func, ast.Name)}
    helpers = {n.name for n in nodes if isinstance(n, ast.FunctionDef)} & calls
    writes = sum(isinstance(n, ast.Subscript) and isinstance(n.ctx, ast.Store) for n in nodes)
    if loops >= 2 and branches >= 2 and (helpers or writes):
        return "L4", "branching_state_or_helper" if tests else "untested_branching_program"
    if loops and (branches or helpers or writes):
        return "L3", "conditional_iteration"
    if loops == 1 or helpers:
        return "L2", "single_loop_or_recursion"
    if (
        not loops
        and not branches
        and not calls
        and any(isinstance(n, ast.Return) for n in nodes)
        and len(nodes) < 24
    ):
        return "L1", "straight_line"
    return UNKNOWN, "other_python"


def rl_level(row: dict) -> tuple[str, str]:
    template = row["template_id"]
    family = template.rsplit(".", 1)[-1]
    kind = row.get("source_kind")
    payload = row["verifier_payload"]
    if kind == "advanced_math":
        from tools.verified_rl_advanced_math import validate_advanced_math

        if not validate_advanced_math(row):
            raise ValueError("Failed canonical advanced math validation")
        return row["capability_level"], "canonical_advanced_math"
    if kind == "derived_science":
        if not validate_science(row):
            raise ValueError("Failed exact science validation")
        # The generated task was compared above against both independent methods.
        if "density with respect to area" in row["prompt"]:
            return "L5", "normalized_moment_vs_iterated_integrals"
        if row["prompt"].startswith(
            ("A linear chain", "A player's balance", "Discretize", "A system has")
        ):
            return "L4", "unguided_science_model"
        return "L3", "guided_science"
    if kind == "derived_graph":
        if not validate_graph(row):
            raise ValueError("Failed graph validation")
        if family in {"period", "closed", "lumping", "stationary"}:
            return "L4", "transition_structure"
        return "L3", "two_step_graph"
    if kind == "derived_quantitative":
        if not validate_quantitative(row):
            raise ValueError("Failed quantitative validation")
        return "L3", "quantitative_model"
    if kind == "arithmetic_v2":
        if family in {"unit_conversion", "order_of_operations"}:
            return "L3", "compound_arithmetic"
        return "L2", "standard_arithmetic"
    if kind == "revalidated_math":
        return ("L3", "matrix_or_graph") if family != "arithmetic_mixed" else ("L2", "arithmetic")
    if row["rl_track"] == "swe_workspace":
        initial, final = payload["starter_files"], payload["reference_files"]
        changed = [path for path in final if initial.get(path) != final[path]]
        if len(changed) >= 2 and payload.get("public_test_code") and payload.get("test_code"):
            return "L4", "multiple_changed_modules"
        return UNKNOWN, "single_file_edit"
    if row["rl_track"] == "code_algo":
        return python_structure(row["ground_truth"], payload["test_code"])
    if "generation" not in row:
        return UNKNOWN, "unmapped"
    gen = row["generation"]
    expected = generated_task(row["split"], row["rl_track"], family, gen["index"], gen["seed"])
    if row != expected:
        raise ValueError(f"Generated task mismatch: {template}")
    if payload.get("tool_job", {}).get("mode") == "staged":
        return "L4", "conditional_file_handoff"
    if family in {"read", "lookup", "last", "equality", "reflexive", "addition"}:
        return "L1", "direct_lookup_or_identity"
    if family in {
        "linear",
        "crates",
        "sum",
        "count",
        "maximum",
        "commute",
        "cancellation",
        "distribute",
        "compose",
        "length",
        "association",
        "average",
        "relay",
    }:
        return "L2", "standard_method"
    if family in {"forbidden", "inversions", "necklaces", "draws", "switches", "seats"}:
        return "L4", "constraint_or_symmetry_count"
    return "L3", "routine_generated_steps"


def _single_lean_tactic(words: list[str]) -> bool:
    if not words or words[0] not in {
        "simp", "simp_all", "ring", "ring_nf", "omega", "norm_num", "linarith", "decide",
    }:
        return False
    if len(words) == 1:
        return True
    if words[1] != "[":
        return False
    # The first matching close must end the proof, even if a later tactic also ends in ']'.
    depth = 0
    for i, word in enumerate(words[1:], start=1):
        if word == "[":
            depth += 1
        elif word == "]":
            depth -= 1
            if depth == 0:
                return i == len(words) - 1
    return False


def lean_structure(text: str) -> tuple[str, str]:
    code = text.strip().removeprefix("\x60\x60\x60lean4").removesuffix("\x60\x60\x60").strip()
    try:
        tokens = _lean_tokens(code)
    except ValueError:
        return UNKNOWN, "unparsed_lean"
    if any(token in {"sorry", "admit", "sorryAx", "axiom", "unsafe"} for token, _, _ in tokens):
        return UNKNOWN, "incomplete_or_unchecked_lean"
    if tokens and tokens[0][0] in {"theorem", "lemma"}:
        declarations = _lean_declarations(tokens)
        if len(declarations) != 1:
            return UNKNOWN, "unresolved_declaration"
        body = declarations[0][2] + 1
        if body >= len(tokens) or tokens[body][0] != "by":
            return UNKNOWN, "unresolved_declaration"
        tokens = tokens[body + 1:]
    # Exact tokens exclude nested comments, string contents and quoted identifiers.
    words = [word for word, _, _ in tokens]
    if set(words).intersection({"theorem", "lemma", "def", "instance", "example"}):
        return UNKNOWN, "multiple_declarations"
    code = " ".join(words)
    if re.fullmatch(r"rfl|trivial|assumption|exact \w+", code):
        return "L1", "direct_term"
    if _single_lean_tactic(words):
        return "L2", "single_tactic"
    tactics = {LEAN_TACTIC_ALIASES.get(word, word) for word in words}.intersection({
        "have", "obtain", "induction", "cases", "rcases", "by_cases", "by_contra", "calc", "rw",
        "simp", "apply", "exact", "refine", "linarith", "ring", "omega", "constructor",
    })
    if (
        {"induction", "cases", "rcases", "by_cases", "by_contra", "calc"} & tactics
        and {"obtain", "have"} & tactics
        and len(tactics) >= 4
    ):
        return "L4", "case_or_calculation_with_intermediate_claims"
    if len(tactics) >= 2:
        return "L3", "combined_tactics"
    return UNKNOWN, "other_lean"


def sft_level(row: dict, *, masked_turns=()) -> tuple[str, str]:
    domain = row["domain"]
    replies = [
        m["content"]
        for i, m in enumerate(row["messages"])
        if m["role"] == "assistant" and m.get("loss") is not False and i not in masked_turns
    ]
    if not replies:
        return UNKNOWN, "no_supervised_turn"
    answer = replies[-1]
    if domain == "lean4_formal":
        return lean_structure(answer)
    if domain in {"research_math_2026", "research_math_disproof_2026"}:
        if re.search(
            r"counterexample|false as (?:stated|written)|contradiction", answer, re.I
        ) and re.search(r"\b(?:let|take|choose|define)\b", answer, re.I):
            return "L4", "counterexample_candidate"
        if re.search(r"\b(?:proof|lemma|claim|bound|inequality)\b", answer, re.I) and re.search(
            r"\\(?:sum|int|lim|prod|begin\{align|sup)\b", answer
        ):
            return "L4", "derivation_candidate"
    if domain in {"scientific_pde_2026", "opus55_general_reasoning"}:
        code = re.search(r"\x60{3}python\n(.*?)\x60{3}", answer, re.S)
        if code:
            return python_structure(code[1])
    if len(replies) >= 3:
        edited = False
        for turn in replies:
            if "<tool_call>" in turn:
                if edited and re.search(
                    r"\b(?:pytest|unittest|npm test|go test|cargo test|run_tests)\b", turn
                ):
                    return "L4", "edit_then_test_candidate"
                edited |= bool(
                    re.search(r"apply_patch|edit_file|write_file|replace_string|\bEdit\b", turn)
                )
    return UNKNOWN, "insufficient_evidence"


def read_filter(path: Path) -> tuple[dict, dict]:
    manifest = json.loads((path / "manifest.json").read_bytes())
    digest = manifest.pop("content_sha256")
    index = path / "exclusions.jsonl.gz"
    if (
        digest != sha256(canonical(manifest)).hexdigest()
        or file_sha256(index) != manifest["index"]["sha256"]
    ):
        raise ValueError("Replay filter digest mismatch")
    manifest["content_sha256"] = digest
    rows = {}
    count = 0
    with gzip.open(index) as stream:
        for count, raw in enumerate(stream, 1):
            row = json.loads(raw)
            if row["kind"] == "cpt":
                continue
            key = row["file"], row["start"]
            if key in rows or row["kind"] not in {"sft", "sft_mask"}:
                raise ValueError("Invalid SFT index entry")
            rows[key] = row
    if count != manifest["index"]["rows"]:
        raise ValueError("Replay index length mismatch")
    return manifest, rows


def first_row_weight(path: Path) -> int:
    """Include the byte-zero draw and EOF wrap, excluding the file's last byte."""
    size = path.stat().st_size
    window = 65536
    with path.open("rb") as tail:
        while True:
            tail.seek(max(0, size - window))
            suffix = tail.read()
            previous = suffix.rfind(b"\n", 0, -1)
            if previous >= 0:
                return len(suffix) - previous - 1
            if window >= size:
                return size - 1
            window *= 2


def sft_records(directory: Path, cache: Path, manifest: dict, exclusions: dict):
    from tools.prepare_general_replay_filter import failure_mask

    # Same physical blocks as prepare_general_replay_filter. No BPE cache writes.
    encoding = manifest["rules"]["encoding"]
    encoder = sha256(canonical(encoding)).digest()
    headers = sha256()
    for name in BUCKETS:
        digest = sha256()
        offset = 0
        prev_width = 0
        with (directory / name).open("rb") as source:
            while lines := source.readlines(16 << 20):
                key = sha256(encoder + struct.pack("<Q", offset))
                for line in lines:
                    key.update(line)
                    digest.update(line)
                part = cache / f"{name}.{key.hexdigest()}.bin"
                with part.open("rb") as tokens:
                    for line in lines:
                        header = tokens.read(HEADER.size)
                        start, length, targets, flag, _ = HEADER.unpack(header)
                        ids = tokens.read(length * 4)
                        if start != offset or len(ids) != length * 4 or flag != 0:
                            raise ValueError(f"Unverified SFT block: {name}:{start}")
                        headers.update(header)
                        headers.update(sha256(ids).digest())
                        excluded = exclusions.pop((name, start), {})
                        if excluded and (
                            excluded["end"] != offset + len(line)
                            or excluded["sha256"] != sha256(line).hexdigest()
                        ):
                            raise ValueError("Wrong SFT exclusion boundary or contents")
                        raw_ok = (
                            name in BUCKETS[:2]
                            and len(line) <= 4096 * 28
                            and 2 <= length <= 4096
                            and targets > 0
                        )
                        kept = excluded.get("kind") != "sft"
                        masked, turns = 0, []
                        row = json.loads(line)
                        if excluded.get("kind") == "sft_mask":
                            issues = set()
                            turns, masked = failure_mask(row, ids, issues)
                            if (issues or not 0 < masked < targets or masked != excluded["masked_targets"]
                                    or canonical(turns) != canonical(excluded["failed_turns"])):
                                raise ValueError(f"SFT action mask mismatch: {name}:{start}")
                        # randint(0, size-2) advances one line unless the offset is zero.
                        # First row also gets EOF wrap. The second loses byte zero.
                        width = (
                            first_row_weight(directory / name)
                            if start == 0
                            else prev_width - int(start == prev_width)
                        )
                        yield (
                            name,
                            row,
                            raw_ok,
                            kept,
                            targets,
                            masked,
                            turns,
                            width,
                        )
                        prev_width = len(line)
                        offset += len(line)
                    if tokens.read(1):
                        raise ValueError("Unexpected trailing token data")
        if digest.hexdigest() != manifest["inputs"]["sft"][name]:
            raise ValueError(f"Changed SFT input: {name}")
    if exclusions or headers.hexdigest() != manifest["stats"]["sft"]["ids_and_masks_sha256"]:
        raise ValueError("SFT cache or coordinate mismatch")


def sft_summary(directory: Path, cache: Path, manifest: dict, exclusions: dict) -> dict:
    totals = defaultdict(Counter)
    domains = defaultdict(lambda: defaultdict(Counter))
    reasons = defaultdict(Counter)
    weights = defaultdict(Counter)
    supervised = defaultdict(Counter)
    sizes = {name: (directory / name).stat().st_size - 1 for name in BUCKETS}
    for name, row, eligible, kept, targets, masked, turns, width in sft_records(
        directory, cache, manifest, exclusions
    ):
        raw = sft_level(row)
        filtered = sft_level(row, masked_turns=turns) if turns else raw
        splits = ["train"]
        if kept:
            splits.append("filtered")
        if eligible:
            splits.append("eligible_4096")
            if kept:
                splits.append("filtered_4096")
        for split in splits:
            level, reason = filtered if split.startswith("filtered") else raw
            totals[split][level] += 1
            supervised[split][level] += targets - (masked if split.startswith("filtered") else 0)
            reasons[split][reason] += 1
            domains[split][row["domain"]][level] += 1
            if split.endswith("4096"):
                weights[split][level] += width / sizes[name]
    validation = directory / "val.jsonl"
    if file_sha256(validation) != manifest["references"]["validation"]["sft_sha256"]:
        raise ValueError("Changed validation input")
    with validation.open("rb") as stream:
        for raw in stream:
            row = json.loads(raw)
            level, reason = sft_level(row)
            totals["validation"][level] += 1
            domains["validation"][row["domain"]][level] += 1
            reasons["validation"][reason] += 1
    expected = manifest["stats"]["sft"]["total"]
    if (
        sum(totals["train"].values()) != expected["rows"]
        or sum(totals["filtered"].values()) != expected["kept"]
        or sum(supervised["filtered"].values()) != expected["kept_targets"]
    ):
        raise ValueError("SFT aggregate mismatch")
    return {
        "levels": totals,
        "domains": domains,
        "evidence": reasons,
        "target_tokens": supervised,
        "first_accepted_probability": {
            k: {level: w / sum(v.values()) for level, w in v.items()} for k, v in weights.items()
        },
    }


def rl_inventory(directory: Path) -> tuple[dict, dict]:
    manifest = load_admitted_manifest(directory)
    tasks = {}
    counts = defaultdict(lambda: defaultdict(Counter))
    evidence = defaultdict(Counter)
    advanced = defaultdict(Counter)
    for name in [*(f"train/{x}" for x in TIER_FILES.values()), "eval.jsonl"]:
        with (directory / name).open("rb") as stream:
            for line in stream:
                row = json.loads(line)
                level, reason = rl_level(row)
                split, track = row["split"], row["rl_track"]
                counts[split][track][level] += 1
                evidence[split][reason] += 1
                if row.get("source_kind") == "advanced_math":
                    advanced["train"][level] += 1
                if split == "train":
                    tasks[row["task_id"]] = row["source_dataset"], level, track, row["template_id"]
    inventory = {"levels_by_track": counts, "evidence": evidence}
    if advanced or "advanced_math_holdout" in manifest:
        from tools.build_verified_rl import read_advanced_math_holdout
        from tools.verified_rl_advanced_math import RL_COUNT

        if advanced["train"].total() != RL_COUNT:
            raise ValueError("Incomplete advanced math inventory")
        probes = read_advanced_math_holdout(directory, manifest)
        for task in probes:
            if task["task_id"] in tasks:
                raise ValueError("Advanced math holdout appeared in training")
            advanced["holdout"][task["capability_level"]] += 1
        inventory["advanced_math"] = advanced
    return inventory, tasks


def targeted_level(record: dict, tasks: dict, *, checked_layout: bool = False) -> str:
    kind = record.get("recovery_kind")
    if kind == "advanced_math":
        return UNKNOWN  # Handled separately by exact reconstruction of the stored episode.
    if checked_layout and record.get("tool_checked") is True:
        if record.get("failure_ranges") and kind in {
            "model_check",
            "correct_calculation",
            "module_partial_retry",
            "module_transfer_retry",
            "git_contract_retry",
        }:
            return "L5"
        if kind in {"model_confirm", "module_transfer_clean", "git_contract"}:
            return "L4"
    if record.get("instance") in tasks:
        return tasks[record["instance"]][1]
    return UNKNOWN


def _check_math_record(record: dict, task: dict, tokens) -> str:
    """Rebuild the admitted program, exact receipt, answer and both complete loss spans."""
    from src.rl_v3.envs import render_user_prompt_for_task, system_prompt_for_task
    from src.sft_loss_mask import encode_assistant_only_episode
    from tools.build_verified_rl_admission import _math_tokenizer
    from tools.phase2b_sources import format_tool_call_block
    from tools.verified_rl_advanced_math import demo_program

    action = format_tool_call_block("run_python", {"code": demo_program(task)})
    value = task["ground_truth"]
    messages = [
        ("system", system_prompt_for_task(task)), ("user", render_user_prompt_for_task(task)),
        ("assistant", action), ("tool", value), ("assistant", rf"\boxed{{{value}}}"),
    ]
    expected = encode_assistant_only_episode(_math_tokenizer(), messages, max_tokens=REPLAY_LIMIT)
    start = record["offset"]
    actual = tokens[start:start + record["tokens"]].tolist()
    if (actual != list(expected.input_ids)
            or canonical(record["supervised_ranges"]) != canonical(expected.supervised_ranges)
            or any(record.get(k) != task[k] for k in (
                "template_author", "template_id", "capability_level", "difficulty_tier", "source_date",
            ))):
        raise ValueError("Advanced math replay differs from its canonical episode")
    return task["capability_level"]


def targeted_inventory(replay: TargetedReplay, tasks: dict, *, advanced_math: bool = False) -> dict:
    pools = defaultdict(lambda: defaultdict(Counter))
    demos = {}
    if advanced_math:
        from tools.verified_rl_advanced_math import advanced_math_demos

        demos = {task["task_id"]: task for task in advanced_math_demos()}
        if demos.keys() & tasks.keys():
            raise ValueError("Math demonstration appeared in RL training")
    for pool, rows in replay.pools.items():
        for i, row in enumerate(rows):
            instance = row.get("instance")
            if row.get("recovery_kind") == "advanced_math":
                if pool != "sft_math" or instance not in demos:
                    raise ValueError("Unexpected or duplicated advanced math replay record")
                level = _check_math_record(row, demos.pop(instance), replay.tokens)
                pools[pool]["advanced_math"][level] += 1
                reason = "canonical_advanced_math"
            else:
                # A failure cap makes the loader verify complete action and receipt boundaries.
                checked = replay.max_failure_tokens is not None
                level = targeted_level(row, tasks, checked_layout=checked)
                if level == UNKNOWN:
                    reason = "insufficient_evidence"
                elif targeted_level(row, {}, checked_layout=checked) != UNKNOWN:
                    reason = "tool_structure_proxy"
                else:
                    reason = "matched_rl_task_proxy"
            pools[pool]["all"][level] += 1
            pools[pool]["evidence"][reason] += 1
            if i not in replay.excluded_indices[pool]:
                pools[pool]["eligible"][level] += 1
                pools[pool]["eligible_evidence"][reason] += 1
    if demos:
        raise ValueError("Missing advanced math replay records")
    return pools


def _check_legacy_batch(name: str, batch: dict, rnd: int) -> None:
    # Each episode needs at least one target. Its first token has no predictor.
    where = f"{name} at round {rnd}"
    if batch.keys() - {"sources", "examples", "tokens", "kinds", "targets"}:
        raise ValueError(f"Unexpected targeted replay metadata without filter in {where}")
    examples = batch.get("examples")
    tokens = batch.get("tokens", REPLAY_LIMIT)
    targets = batch.get("targets", examples)
    if (
        any(type(n) is not int for n in (examples, tokens, targets))
        or not 0 < examples <= targets <= tokens - examples
        or tokens > REPLAY_LIMIT
        or (
            name.startswith("cpt_")
            and "tokens" in batch
            and "targets" in batch
            and targets != tokens - examples
        )
    ):
        raise ValueError(f"Invalid legacy replay counts in {where}")
    kinds = batch.get("kinds", {})
    if (
        not isinstance(kinds, dict)
        or any(type(n) is not int or n <= 0 for n in kinds.values())
        or sum(kinds.values()) > examples
    ):
        raise ValueError(f"Invalid legacy replay kind counts in {where}")


class _ReplayBinding:
    """Check one window without consuming the caller's replay stream."""

    def __init__(self, replay: TargetedReplay, filter_sha256: str, allow_legacy: bool):
        # _audit_indices advances the observed cursors. Share the immutable pools.
        self.replay = copy(replay)
        self.replay.cursors = {}
        self.replay.draws = 0
        self.filter_sha256 = filter_sha256
        self.allow_legacy = allow_legacy
        self.legacy = None
        self.successors_sha256 = None
        self.edges = defaultdict(dict)

    def check(self, row: dict) -> None:
        rnd = row["rollout_round"]
        batches = row.get("targeted_replay", {})
        if not isinstance(batches, dict):
            raise ValueError(f"Invalid targeted replay at round {rnd}")
        legacy = "general_replay_filter" not in row
        if self.legacy is not None and self.legacy != legacy:
            raise ValueError(f"Mixed legacy and versioned replay at round {rnd}")
        self.legacy = legacy
        for name, batch in batches.items():
            if name not in self.replay.pools or not isinstance(batch, dict):
                raise ValueError(f"Invalid targeted replay pool {name} at round {rnd}")
        if legacy:
            if not self.allow_legacy:
                raise ValueError(f"Missing general replay filter at round {rnd}")
            for name, batch in batches.items():
                _check_legacy_batch(name, batch, rnd)
            return

        # The trainer logs the active filter even on targeted draws (used=false).
        general = row["general_replay_filter"]
        if not isinstance(general, dict) or general.get("content_sha256") != self.filter_sha256:
            raise ValueError(f"General replay filter mismatch at round {rnd}")
        has_draw = "targeted_replay" in row
        if has_draw != bool(row["updated"] or row.get("replay_only_update")):
            raise ValueError(f"Inconsistent replay draw at round {rnd}")
        for field in ("sft_ce", "cpt_ce"):
            if has_draw:
                loss = row.get(field)
                if type(loss) not in (int, float) or not 0 <= loss <= sys.float_info.max:
                    raise ValueError(f"Missing or invalid {field} at round {rnd}")
            elif field in row:
                raise ValueError(f"Unexpected {field} on idle round {rnd}")
        if general.get("used") is not (has_draw and not batches):
            raise ValueError(f"General replay filter usage mismatch at round {rnd}")
        if has_draw:
            self._check_draw(batches, rnd)

    def _check_draw(self, batches: dict, rnd: int) -> None:
        # General draws have an empty dict. Idle rounds consume no draw.
        self.replay.draws += 1
        if self.successors_sha256 is None:
            if not batches:
                # Only the first draw may be general before an indexed pair anchors the order.
                if self.replay.draws > 1:
                    raise ValueError(f"Consecutive general replay draws at round {rnd}")
                return
            first = next(iter(batches.values()))
            digest = first.get("successors_sha256")
            draw = first.get("draw")
            if (
                not isinstance(digest, str)
                or not re.fullmatch(r"[0-9a-f]{64}", digest)
                or type(draw) is not int
                or draw < self.replay.draws
            ):
                raise ValueError(
                    f"Invalid initial replay draw or successor binding at round {rnd}"
                )
            self.successors_sha256 = digest
            self.replay.draws = draw
        _check_pair(self.replay, batches)
        for name, batch in batches.items():
            try:
                expected = _audit_indices(
                    self.replay, name, batch, self.edges[name], self.successors_sha256
                )
            except (KeyError, TypeError, ValueError) as exc:
                raise ValueError(
                    f"Invalid targeted replay in {name} at round {rnd}: {exc}"
                ) from exc
            # Canonical JSON distinguishes bool, float and int even when Python equates them.
            if canonical(expected) != canonical(batch):
                raise ValueError(f"Targeted replay pack mismatch in {name} at round {rnd}")

    def summary(self, has_batches: bool) -> dict:
        for name, links in self.edges.items():
            _check_partial_cycle(name, links, len(self.replay.pools[name]))
        status = "unbound_legacy" if self.legacy else "matched"
        return {
            "general_filter": status,
            "targeted_replay": status if has_batches else "no_batches",
        }


def exposure(
    rows,
    tasks: dict,
    *,
    filter_sha256: str | None = None,
    replay: TargetedReplay | None = None,
    allow_legacy: bool = False,
) -> dict:
    """Bind a CLI window to its inventories, allowing historical V6/R12 logs by request."""
    if (filter_sha256 is None) != (replay is None):
        raise ValueError("Replay binding requires both a filter digest and targeted replay")
    binding = None
    if replay is not None and filter_sha256 is not None:
        binding = _ReplayBinding(replay, filter_sha256, allow_legacy)
    by_source = defaultdict(set)
    by_hash = {}
    for task, (source, level, track, template) in tasks.items():
        by_source[source].add(level)
        by_hash[blake2b(task.encode(), digest_size=8).hexdigest()] = level, track, template
    if len(by_hash) != len(tasks):
        raise ValueError("Ambiguous online task hash")
    measured = defaultdict(Counter)
    scheduled = defaultdict(Counter)
    scheduled_sources = Counter()
    mixed_high = Counter()
    uncertain = Counter()
    online, draws, targeted = Counter(), Counter(), Counter()
    process = defaultdict(Counter)
    targeted_batches = Counter()
    known_ids = set()
    practice_ids = set()
    online_ids = set()
    counts = Counter()
    for rec in rows:
        if binding is not None:
            binding.check(rec)
        counts["rounds"] += 1
        counts["updates"] += rec["updated"]
        balances = {
            key: Counter({f: val[f] for f in FIELDS}) for key, val in rec["by_source"].items()
        }
        if sum(v["groups"] for v in balances.values()) != rec["total_groups"]:
            raise ValueError("Incomplete source counts")
        for sample in rec["curriculum"].get("practice", []):
            task_id = sample["task_id"]
            source, level, _, template = tasks[task_id]
            if template != sample["template_id"]:
                raise ValueError("Practice task family mismatch")
            values = {f: sample[f] for f in FIELDS}
            balances[source].subtract(values)
            measured[level].update(values)
            known_ids.add(task_id)
            counts["task_id_groups"] += sample["groups"]
            if sample.get("scheduled") is True:
                practice_ids.add(task_id)
                counts["scheduled_practice_groups"] += sample["groups"]
                scheduled[level].update(values)
                scheduled_sources[sample.get("source_kind", source)] += sample["groups"]
            elif sample.get("scheduled") is False:
                counts["ordinary_task_id_groups"] += sample["groups"]
            elif "scheduled" not in sample:
                counts["unspecified_schedule_groups"] += sample["groups"]
            else:
                raise ValueError("Invalid scheduling flag")
        for source, counter in balances.items():
            if min(counter.values()) < 0 or source not in by_source:
                raise ValueError(f"Unmatched practice/source: {source}")
            levels = by_source[source]
            if len(levels) == 1:
                level = next(iter(levels))
                counts["uniform_source_groups"] += counter["groups"]
            else:
                level = "mixed_source"
                if levels <= HIGH:
                    mixed_high.update(counter)
                elif HIGH.intersection(levels) or UNKNOWN in levels:
                    uncertain.update(counter)
            measured[level].update(counter)
        samples = rec.get("online_replay", {}).get("draws", [])
        for sample in samples:
            key = sample["task_hash"]
            level, track, template = by_hash[key]
            if sample["track"] != track or sample["family"] != template:
                raise ValueError("Online sample identity mismatch")
            online_ids.add(key)
            online[level] += 1
            draws[level] += sample["targets"]
            verified = sample.get("verified_process")
            status = str(verified).lower() if type(verified) is bool else UNKNOWN
            process[status][level] += 1
        for name, batch in rec.get("targeted_replay", {}).items():
            targeted[name] += batch["examples"]
            indexed = all(k in batch for k in ("indices", "content_sha256", "max_failure_tokens"))
            targeted_batches["indexed" if indexed else "unindexed"] += 1
    lower = sum((measured[level] for level in sorted(HIGH)), mixed_high)
    upper = lower + uncertain + measured[UNKNOWN]
    result = {
        "counts": counts,
        "distinct_identified_tasks": len(known_ids),
        "distinct_practice_tasks": len(practice_ids),
        "scheduled_practice_by_level": scheduled,
        "scheduled_practice_groups_by_source": scheduled_sources,
        "observed": measured,
        "l4_l6_proxy_lower": lower,
        "l4_l6_proxy_upper": upper,
        "online_examples": online,
        "online_examples_by_verified_process": process,
        "online_targets": draws,
        "online_distinct_tasks": len(online_ids),
        "targeted_examples_by_pool": targeted,
        "targeted_logged_batches": targeted_batches,
    }
    if binding is not None and counts["rounds"]:
        result["replay_binding"] = binding.summary(bool(targeted_batches))
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rl-dir", type=Path, required=True)
    parser.add_argument("--targeted-replay-dir", type=Path, required=True)
    parser.add_argument("--sft-dir", type=Path, required=True)
    parser.add_argument("--filter-dir", type=Path, required=True)
    parser.add_argument("--cache-dir", type=Path, required=True)
    parser.add_argument("--metrics", type=Path, required=True)
    parser.add_argument("--start-round", type=int, required=True)
    parser.add_argument("--end-round", type=int, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    args = parser.parse_args()
    if args.out_dir.exists():
        raise FileExistsError(args.out_dir)
    manifest, exclusions = read_filter(args.filter_dir)
    refs = manifest["references"]["sources"]
    if ("v7" in refs) != ("r14" in refs):
        raise ValueError("Incomplete advanced math references")
    rl_key, replay_key = ("v7", "r14") if "v7" in refs else ("v6", "r12")
    if refs[rl_key]["manifest_sha256"] != file_sha256(args.rl_dir / "manifest.json"):
        raise ValueError("Different RL corpus from replay filter")
    if manifest["inputs"]["sft"]["manifest.json"] != file_sha256(args.sft_dir / "manifest.json"):
        raise ValueError("Different SFT corpus from replay filter")
    replay = TargetedReplay(args.targeted_replay_dir, 248044, max_failure_tokens=256)
    if refs[replay_key]["content_sha256"] != replay.content_sha256:
        raise ValueError("Different targeted replay from replay filter")
    rl, tasks = rl_inventory(args.rl_dir)
    if ("advanced_math" in rl) != (rl_key == "v7"):
        raise ValueError("Advanced math inventory and filter references disagree")
    telemetry = exposure(
        _window(args.metrics, args.start_round, args.end_round),
        tasks,
        filter_sha256=manifest["content_sha256"],
        replay=replay,
        allow_legacy=rl_key == "v6",
    )
    targeted = targeted_inventory(replay, tasks, advanced_math=rl_key == "v7")
    sft = sft_summary(args.sft_dir, args.cache_dir, manifest, exclusions)
    summary = {
        "filter_sha256": manifest["content_sha256"],
        "inventory_sources": {rl_key: refs[rl_key], replay_key: refs[replay_key]},
        "targeted_max_failure_tokens": replay.max_failure_tokens,
        "rounds": [args.start_round, args.end_round],
        "rl": rl,
        "sft": sft,
        "targeted": targeted,
        "exposure": telemetry,
    }
    args.out_dir.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=args.out_dir.parent) as temporary:
        result = Path(temporary)
        (result / "summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")
        result.rename(args.out_dir)
    print(args.out_dir / "summary.json")


if __name__ == "__main__":
    main()
