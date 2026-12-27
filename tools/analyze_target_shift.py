# SPDX-License-Identifier: Apache-2.0
"""Check necessary numerical conditions in complete eval_target_shift.py V1 reports.

Python outputs are candidate values, possibly intermediate results. All counts use
exact rationals. display_only_ids lists strict disagreements that coincide in
binary64, which can also lose precision for large values. The strict score
comes from V1 rewards, including credited responses without a submitted_value.
"""
import argparse
from collections import Counter
from dataclasses import dataclass
from fractions import Fraction
import hashlib
import json
from pathlib import Path
import re
import sys
from typing import Callable

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.rlvr_verifiers import _verify_exact_number


DATA = Path(__file__).with_name("target_shift.json")
DATASET_SHA256 = "53213ec9a31b6be82959f37c277d85c3d95968f05772e84a28594c015f1bac7e"
FORMAT = "Return a single exact number without units, as an integer or a fraction in lowest terms."
PYTHON_ERRORS = {"syntax", "assertion", "name", "type", "value", "index", "key", "arithmetic",
                 "import", "timeout", "sandbox", "unknown"}


@dataclass(frozen=True)
class Target:
    quantity: str
    kind: str
    lower: Fraction | int
    upper: Fraction | int
    quantum: Fraction | int | None = None
    inclusive: bool = False

    def violations(self, value: Fraction) -> list[str]:
        failures = []
        if value <= 0 or (self.kind == "probability" and value >= 1):
            failures.append("domain")
        if self.kind == "count" and value.denominator != 1:
            failures.append("integer")
        inside = self.lower <= value <= self.upper if self.inclusive else self.lower < value < self.upper
        if not inside:
            failures.append("bounds")
        if self.quantum and value % self.quantum:
            failures.append("granularity")
        return failures


@dataclass(frozen=True)
class Pair:
    targets: tuple[Target, Target]
    relation: str
    consistent: Callable[[Fraction, Fraction], bool]


def inspection(first_group, first_flagged, second_flagged):
    # Both conditional samples have more misses than hits.
    flagged = first_flagged + second_flagged
    a = Target("P(group 1 | flagged)", "probability", 0, Fraction(1, 2), Fraction(1, flagged))
    b = Target("P(flagged | group 1)", "probability", 0, Fraction(1, 2), Fraction(1, first_group))
    return Pair((a, b), f"{flagged} * a = {first_group} * b", lambda x, y: flagged * x == first_group * y)


def tank(initial, added, items, per_item, scale, small, large):
    # First use is a whole number of small units below half the initial supply.
    total = initial + added
    lower = items * per_item
    upper = lower + Fraction(initial, 2)
    a = Target(f"used ({small})", "amount", lower, upper, 1)
    b = Target(f"left ({large})", "amount", (total - upper) / scale, Fraction(total - lower, scale),
               Fraction(1, scale))
    return Pair((a, b), f"a + {scale} * b = {total}", lambda x, y: x + scale * y == total)


def recorder(width, height, overhead, limit):
    # Count just two rectangles: all x at small y fit, large x at large y fail.
    total = width * height
    fit = width * (limit // (width + overhead))
    first_large = width // 2 + 1
    late = (width - first_large + 1) * (height - limit // (first_large + overhead))
    a = Target("within limit", "count", fit, total - late, inclusive=True)
    b = Target("over limit", "count", late, total - fit, inclusive=True)
    return Pair((a, b), f"a + b = {total}", lambda x, y: x + y == total)


def springs(soft, force):
    # Under equal force the stiffer spring stretches less than the softer one.
    single = Fraction(100 * force, soft)
    a = Target("effective stiffness (N/m)", "positive", Fraction(soft, 2), soft)
    b = Target("extension (cm)", "positive", single, 2 * single)
    return Pair((a, b), f"a * b = {100 * force}", lambda x, y: x * y == 100 * force)


def microstates(devices, modes, active):
    total = (1 + modes) ** devices
    block = modes ** active  # Each active subset contributes a whole block of configurations.
    a = Target("favourable settings", "count", 0, total, block)
    b = Target("probability", "probability", 0, 1, Fraction(block, total))
    return Pair((a, b), f"a = {total} * b", lambda x, y: x == total * y)


def walk_time(end, start, move_probability, duration, unit):
    # Expected squared displacement grows by move_probability per active draw.
    near, far = sorted((start, end - start))
    lower, upper = near ** 2 / move_probability, far ** 2 / move_probability
    a = Target("expected draws", "positive", lower, upper)
    b = Target(f"expected duration ({unit})", "positive", duration * lower, duration * upper)
    return Pair((a, b), f"{duration} * a = b", lambda x, y: duration * x == y)


RULES = {
    "inspection-1": inspection(84, 21, 34), "inspection-2": inspection(96, 27, 39),
    "tank-1": tank(1820, 445, 13, 23, 1000, "g", "kg"),
    "tank-2": tank(2310, 275, 17, 38, 100, "cm", "m"),
    "recorder-1": recorder(12, 9, 3, 46), "recorder-2": recorder(14, 11, 2, 54),
    "springs-1": springs(35, 8), "springs-2": springs(44, 9),
    "microstates-1": microstates(7, 4, 3), "microstates-2": microstates(8, 2, 3),
    "walk_time-1": walk_time(11, 4, Fraction(2, 8), Fraction(35, 1000), "s"),
    "walk_time-2": walk_time(13, 5, Fraction(2, 9), Fraction(42, 60), "min"),
}


def require(condition, field):
    if not condition:
        raise ValueError(f"invalid {field}")


def last_python(row):
    """Failures preserve the last successful observation. Non-scalar successes clear it."""
    value = None
    succeeded = False
    prefix = "\n<|im_start|>tool\n"
    suffix = "<|im_end|>\n<|im_start|>assistant\n"
    columns = row["python_results"], row["turn_tool_status"], row["turns"]
    require(all(isinstance(column, list) and column for column in columns), "turn arrays")
    for index, (kind, status, turn) in enumerate(zip(*columns, strict=True)):
        feedback = turn["feedback_chatml"]
        require(isinstance(feedback, str) and status in ("ok", "error", "none", "rejected"), "tool turn")
        if kind is None:  # Includes knowledge searches and dispatch errors before Python starts.
            continue
        require(isinstance(kind, str), "Python result type")
        if kind in PYTHON_ERRORS:
            require(status == "error", "Python failure status")
            continue
        require(status == "ok" and kind in ("single_value", "other_output"), "Python result")
        succeeded = True
        if not feedback:
            # Dispatch can succeed before the rollout runs out of room to append the result.
            limits = ("budget_exhausted", "context_limit_hit", "ended_on_tool_call")
            require(index == len(row["turns"]) - 1 and all(row.get(k) is True for k in limits), "missing feedback")
            value = None
            continue
        feedback = feedback.removeprefix("<|im_end|>")  # The assistant may have emitted it already.
        require(feedback.startswith(prefix) and feedback.endswith(suffix), "Python feedback")
        body = feedback[len(prefix):-len(suffix)]
        literal = body.strip().replace("−", "-")
        scalar = len(body) <= 256 and re.fullmatch(r"[+-]?(?:[0-9]+(?:/[0-9]+|\.[0-9]*)?|\.[0-9]+)", literal)
        value = literal if scalar and not re.search(r"/0+$", literal) else None
        require((value is not None) == (kind == "single_value"), "Python scalar tag")
    require(succeeded is row["python_succeeded"], "python_succeeded")
    return value


def screen(records, source):
    """Use only the two numerical observations and the public scenario conditions."""
    targets, pairs = {}, {}
    for name, rule in RULES.items():
        values = []
        for i, target in enumerate(rule.targets):
            literal = records[name, i][source]
            value = Fraction(literal) if literal is not None else None
            values.append(value)
            failures = target.violations(value) if value is not None else None
            targets[f"{name}/{i}"] = dict(quantity=target.quantity, value=literal, failures=failures)
        failed = None if None in values else not rule.consistent(*values)
        single_hit = any(targets[f"{name}/{i}"]["failures"] for i in (0, 1))
        pairs[name] = dict(relation=rule.relation, failed=failed, single_hit=single_hit)
    return dict(targets=targets, pairs=pairs)


def audit(screened, gold):
    """Compare frozen flags with labels. A pair conflict cannot locate an individual error."""
    targets, pairs = screened["targets"], screened["pairs"]
    valid = {k: v for k, v in targets.items() if v["value"] is not None}
    wrong = {k for k, v in valid.items() if Fraction(v["value"]) != gold[k]}
    hits = {k for k, v in valid.items() if v["failures"]}
    complete = {k for k, v in pairs.items() if v["failed"] is not None}
    wrong_pairs = complete & {k.split("/")[0] for k in wrong}
    conflicts = {k for k in complete if pairs[k]["failed"]}
    singles = {k for k in complete if pairs[k]["single_hit"]}
    require(hits <= wrong and conflicts <= wrong_pairs, "false positive")
    reasons = Counter(reason for v in valid.values() for reason in v["failures"])
    counts = dict(
        targets=len(targets), valid=len(valid), missing=len(targets) - len(valid),
        wrong=len(wrong), hit=len(hits), missed=len(wrong - hits), outside_bounds=reasons["bounds"],
        granularity_only=sum(v["failures"] == ["granularity"] for v in valid.values()),
        reasons_including_overlap=reasons, pairs=len(pairs), complete=len(complete), wrong_pairs=len(wrong_pairs),
        single_hit_pairs=len(singles), relation_hits=len(conflicts), extra_pairs=len(conflicts - singles),
        union_pairs=len(singles | conflicts), missed_pairs=len(wrong_pairs - singles - conflicts),
    )
    missed = {key: valid[key]["value"] for key in sorted(wrong - hits)}
    return dict(counts=counts, missed=missed, extra_pair_ids=sorted(conflicts - singles),
                missed_pair_ids=sorted(wrong_pairs - conflicts - singles), **screened)


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, allow_nan=False).encode()).hexdigest()


def checked_submission(row):
    submitted, final = row["submitted_value"], row["final_answer"]
    require(final is None or (isinstance(final, str) and row["turn_tool_status"][-1] == "none"), "final_answer")
    if submitted is None:
        return None
    require(isinstance(submitted, str) and len(submitted) <= 256
            and re.fullmatch(r"-?[0-9]+(?:/[1-9][0-9]*)?", submitted)
            and str(Fraction(submitted)) == submitted, "submitted_value")
    require(final and _verify_exact_number(final, submitted, integer="/" not in submitted), "submission text")
    lines = final.splitlines()
    if len(lines) > 1 and not re.search(r"\\(?:boxed|fbox)\s*\{", final):
        require(re.match(r"\s*final answer\s*:", lines[-1], re.IGNORECASE), "ambiguous submission")
    return submitted


def extract(report, dataset):
    protocol = report["protocol"]
    require(report["complete"] is True and protocol["schema"] == "atsa-target-shift-v1", "complete V1 report")
    require(protocol["dataset_sha256"] == DATASET_SHA256 and digest(protocol) == report["protocol_sha256"],
            "dataset or protocol digest")
    decode = protocol["decode"]
    require(type(protocol["wave_size"]) is int and protocol["wave_size"] == len(RULES)
            and type(decode["group_size"]) is int and decode["group_size"] == 1
            and type(decode["temperature"]) in (int, float) and decode["temperature"] == 0, "greedy protocol")
    for key in ("evaluator_sha256", "knowledge_sha256"):
        require(re.fullmatch("[0-9a-f]{64}", protocol[key]), key)
    records, prompts = {}, []
    require(isinstance(report["records"], list) and isinstance(protocol["task_ids"], list), "task arrays")
    order = ((pair, i) for i in (0, 1) for pair in dataset)
    for row, task_id, (pair, i) in zip(report["records"], protocol["task_ids"], order, strict=True):
        name = pair["pair_id"]
        track = "stem_logic_long" if pair["family"] in ("springs", "microstates") else "math_tir"
        require(task_id == row["task_id"] == f"target_shift/{name}/{i}" and row["pair_id"] == name
                and row["family"] == pair["family"] and type(row["target"]) is int and row["target"] == i,
                "task identity or order")
        require(row["rl_track"] == track and row["split"] == "eval" and row["verifier_type"] == "math", task_id)
        require(row["prompt"] == f"{pair['scenario']} {pair['questions'][i]} {FORMAT}", "prompt")
        length, ids = row["prompt_tokens"], row["input_ids"]
        require(isinstance(ids, list) and type(length) is int and 0 < length <= len(ids)
                and all(type(token) is int and token >= 0 for token in ids), "tokens")
        prompts.append(ids[:length])
        records[name, i] = dict(submitted_value=checked_submission(row), last_python=last_python(row))
        require(row["python_called"] is any(tag is not None for tag in row["python_results"])
                and row["python_failed"] is any(tag in PYTHON_ERRORS for tag in row["python_results"]), "Python events")
        require(type(row["tool_calls"]) is int and row["tool_calls"] == sum(
            s in ("ok", "error") for s in row["turn_tool_status"]), "tool_calls")
    require(digest(prompts) == protocol["prompt_sha256"], "prompt digest")
    return records


def compare(records):
    overlap = Counter(same=0, different=0, submission_only=0, python_only=0, neither=0)
    display_only_ids = []
    for (name, i), row in records.items():
        a, b = row["submitted_value"], row["last_python"]
        if a is None:
            overlap["python_only" if b is not None else "neither"] += 1
            continue
        if b is None:
            overlap["submission_only"] += 1
            continue
        submitted, observed = Fraction(a), Fraction(b)
        overlap["same" if submitted == observed else "different"] += 1
        if submitted != observed and "." in b and float(submitted) == float(observed):
            display_only_ids.append(f"{name}/{i}")
    return dict(overlap=overlap, display_only_ids=display_only_ids)


def evaluate(path, dataset):
    raw = Path(path).read_bytes()
    report = json.loads(raw)
    checkpoint = report["checkpoint"]
    step = checkpoint["step"]
    require(type(step) is int and step >= 0 and re.fullmatch(rf"step-{step:06d}-round-[0-9]{{6,}}", checkpoint["name"])
            and re.fullmatch("[0-9a-f]{64}", checkpoint["model_sha256"]), "checkpoint")
    records = extract(report, dataset)
    screens = {key: screen(records, key) for key in ("submitted_value", "last_python")}
    gold = {f"{pair['pair_id']}/{i}": Fraction(v) for pair in dataset for i, v in enumerate(pair["answers"])}
    observed = {key: audit(result, gold) for key, result in screens.items()}
    rows = report["records"]
    for row in rows:
        expected = str(gold[f"{row['pair_id']}/{row['target']}"])
        verifier = "exact_fraction" if "/" in expected else "exact_integer"
        payload = row["verifier_payload"]
        require(isinstance(payload, dict) and len(payload) == 1 and payload.get(verifier) is True, "verifier_payload")
        reward, final = row["reward"], row["final_answer"]
        require(row["ground_truth"] == expected and type(reward) in (int, float) and reward in (0, 1), "grading")
        if row["submitted_value"] is not None:
            require(reward == (row["submitted_value"] == expected), "submission reward")
        elif reward:
            # V1 can credit an exact last line even when its stricter multiline parser abstains.
            require(final and _verify_exact_number(final, expected, integer="/" not in expected), "credited answer")
    events = ("tool_calls", "python_called", "python_failed", "python_succeeded")
    totals = {key: sum(row[key] for row in rows) for key in events}
    totals.update(episodes=len(rows), pairs=len(RULES), correct=sum(int(r["reward"]) for r in rows),
                  valid_values=observed["submitted_value"]["counts"]["valid"])
    for key, value in totals.items():
        require(type(report["summary"][key]) is int and report["summary"][key] == value, f"summary.{key}")
    return dict(step=step, checkpoint=checkpoint["name"], model_sha256=checkpoint["model_sha256"],
                report_sha256=hashlib.sha256(raw).hexdigest(), protocol_sha256=report["protocol_sha256"],
                strict_correct=totals["correct"], python_successes=totals["python_succeeded"],
                **compare(records), **observed)


def analyze(paths):
    raw = DATA.read_bytes()
    require(hashlib.sha256(raw).hexdigest() == DATASET_SHA256, "target_shift.json")
    dataset = json.loads(raw)
    try:
        results = [evaluate(path, dataset) for path in paths]
    except (KeyError, TypeError, IndexError) as exc:
        raise ValueError("missing or malformed report field") from exc
    require(len({r["protocol_sha256"] for r in results}) == 1, "protocol comparison")
    require(len({r["step"] for r in results}) == len(results), "duplicate checkpoint step")
    return dict(dataset_sha256=DATASET_SHA256, results=results)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reports", type=Path, nargs="+", metavar="REPORT.json")
    args = parser.parse_args()
    try:
        print(json.dumps(analyze(args.reports), indent=2, allow_nan=False))
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
