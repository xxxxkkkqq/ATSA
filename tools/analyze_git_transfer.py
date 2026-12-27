# SPDX-License-Identifier: Apache-2.0
r"""Measure upstream Git repair coverage in an inclusive RL v3 training window.

Example (use the full metrics log, including rounds before the window):
    python tools/analyze_git_transfer.py --train-dir verified/train \
        --manifest replay/manifest.json --metrics run/metrics.jsonl \
        --start-step 2401 --end-step 2900

Demonstration means ID membership in the supplied replay manifest. Repository
membership comes from the training tasks' source_dataset. Firsts start with the
first logged curriculum.practice round, including ordinary and scheduled draws.
A draw is a whole prompt group. All correct samples in the first successful
group count towards first_success_correct. Only later groups can repeat it.
The log records the intersection of FIRST public pass and final reward. For
ANY public pass, report bounds from the group counts instead of assuming overlap.
"""
import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path


GIT = "upstream_git_fix"
COUNTS = (
    "groups", "episodes", "correct", "mixed", "effective_groups", "policy_tokens", "tokens",
    "workspace_edited", "tested_after_edit", "public_pass_after_edit",
    "first_public_pass_after_edit", "first_public_pass_after_edit_correct",
)
DERIVED = (
    "scheduled_groups", "first_draw_groups", "first_draw_solved_tasks", "first_draw_correct",
    "first_success_groups", "first_success_correct", "after_first_success_groups",
    "repeat_success_groups", "repeat_correct", "public_pass_correct_min", "public_pass_correct_max",
)


def require(condition, description):
    if not condition:
        raise ValueError(f"invalid {description}")


def unique_fields(pairs):
    obj = dict(pairs)
    require(len(obj) == len(pairs), "duplicate JSON field")
    return obj


def records(path):
    with path.open(encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, 1):
            try:
                row = json.loads(line, object_pairs_hook=unique_fields)
            except ValueError as exc:
                raise ValueError(f"{path}:{line_number}: {exc}") from exc
            require(isinstance(row, dict), f"record at {path}:{line_number}")
            yield row


def inventory(train_dir, manifest):
    tasks, templates, ids = {}, {}, set()
    for path in sorted(train_dir.glob("*.jsonl")):
        for task in records(path):
            uid = task["task_id"]
            require(isinstance(uid, str) and uid and uid not in ids, f"training task ID {uid!r}")
            ids.add(uid)
            if task.get("source_kind") != GIT:
                require(not task.get("source_dataset", "").startswith("github.com/"), f"source_kind for {uid}")
                continue
            template, repo = task["template_id"], task["source_dataset"]
            require(task["split"] == "train" and task["rl_track"] == "swe_workspace"
                    and isinstance(template, str) and template and template not in templates
                    and isinstance(repo, str) and repo.strip(), f"upstream task {uid}")
            tasks[uid] = task
            templates[template] = uid
    require(tasks, "training directory (no upstream Git repairs)")

    replay = json.loads(manifest.read_bytes(), object_pairs_hook=unique_fields)
    pools = replay["pools"]
    require(replay["schema"] == "atsa-targeted-replay-v1" and isinstance(pools, dict) and pools
            and pools.keys() == replay["counts"].keys(), "replay manifest")
    demos, git_samples, spans = Counter(), set(), []
    for pool, rows in pools.items():
        require(isinstance(rows, list) and rows, f"replay pool {pool}")
        samples = set()
        for row in rows:
            sample, instance = row["sample_id"], row.get("instance")
            key = sample, row.get("turn")
            require(isinstance(sample, str) and sample and key not in samples, f"replay sample {key}")
            samples.add(key)
            require(type(row["offset"]) is int and type(row["tokens"]) is int and row["tokens"] > 0,
                    f"replay span for {sample}")
            spans.append((row["offset"], row["tokens"]))
            # ReplayPractice.covered takes the union of both ID fields. Older
            # local repairs can lack Git provenance and template metadata.
            matched = {instance, sample} & tasks.keys()
            template = row.get("template_id")
            suffix = sample.rsplit(":", 1)[-1]
            if not matched:
                require(row.get("source_kind") != GIT and template not in templates
                        and suffix not in tasks and not suffix.startswith("git_fix_")
                        and not row["source"].startswith("github.com/"), f"unknown Git sample {sample}")
                continue
            require(len(matched) == 1, f"conflicting replay IDs for {sample}")
            uid = matched.pop()
            task = tasks[uid]
            require(key not in git_samples, f"duplicate Git sample {key}")
            git_samples.add(key)
            local = sample == uid and "source_kind" not in row and "template_id" not in row
            require(instance in (None, uid) and row.get("source_kind", GIT) == GIT
                    and (suffix not in tasks or suffix == uid)
                    and (row["source"] == task["source_dataset"] or local and not row["source"].startswith("github.com/"))
                    and all(row[k] == task.get(k) for k in ("template_id", "source_commit", "source_parent",
                                                            "source_id", "source_dataset") if k in row),
                    f"replay provenance for {sample}")
            demos[uid] += 1
        counts = replay["counts"][pool]
        require(all(type(counts[k]) is int for k in ("examples", "tokens", "distinct_tasks"))
                and counts["examples"] == len(rows) and counts["tokens"] == sum(r["tokens"] for r in rows)
                and counts["distinct_tasks"] == len({r.get("paper_id") or r.get("instance", r["sample_id"]) for r in rows}),
                f"replay counts for {pool}")
    cursor = 0
    for offset, length in sorted(spans):
        require(offset == cursor, "gap or duplicate replay span")
        cursor += length
    return tasks, demos


def git_groups(row, tasks, demos):
    """Reconcile per-task counters with independent per-repository totals."""
    groups, seen = [], set()
    totals = defaultdict(Counter)
    demonstrated_templates = {tasks[uid]["template_id"] for uid in demos}
    practice = row["curriculum"]["practice"]
    require(isinstance(practice, list), "curriculum.practice")
    for group in practice:
        uid = group["task_id"]
        if group["source_kind"] != GIT:
            require(uid not in tasks, f"source_kind for {uid}")
            continue
        require(uid in tasks and uid not in seen, f"unknown or duplicate Git task {uid}")
        seen.add(uid)
        task = tasks[uid]
        repo = task["source_dataset"]
        require(group["template_id"] == task["template_id"] and group.get("source_dataset", repo) == repo
                and group["mode"] == "tools" and group["in_replay"] is (uid in demos)
                and type(group["scheduled"]) is bool and not (group["scheduled"] and uid in demos),
                f"practice identity for {uid}")
        if "replayed_templates" in group:
            replayed = group["replayed_templates"]
            require(isinstance(replayed, list) and bool(replayed) == group["scheduled"]
                    and set(replayed) <= demonstrated_templates, f"scheduled replay for {uid}")
        require(all(type(group[k]) is int and group[k] >= 0 for k in COUNTS), f"counters for {uid}")
        n, correct = group["episodes"], group["correct"]
        if "all_wrong" in group:
            require(type(group["all_wrong"]) is int and group["all_wrong"] == int(not correct), f"all_wrong for {uid}")
        require(group["groups"] == 1 and n > 0 and correct <= n and group["mixed"] == int(0 < correct < n)
                and group["effective_groups"] == int(group["policy_tokens"] > 0)
                and group["effective_groups"] <= min(row["updated"], group["mixed"])
                and group["policy_tokens"] <= group["tokens"], f"policy statistics for {uid}")
        first, joint = group["first_public_pass_after_edit"], group["first_public_pass_after_edit_correct"]
        require(first <= group["public_pass_after_edit"] <= group["tested_after_edit"] <= group["workspace_edited"] <= n
                and max(0, first + correct - n) <= joint <= min(first, correct), f"public tests for {uid}")
        totals[repo].update({k: group[k] for k in COUNTS})
        groups.append(group)
    sources = row["by_source"]
    require(isinstance(sources, dict), "by_source")
    known = {t["source_dataset"] for t in tasks.values()}
    require(totals.keys() == {s for s in sources if s in known or s.startswith("github.com/")}, "Git sources")
    for repo, counts in totals.items():
        require(all(type(sources[repo][k]) is int and sources[repo][k] == v for k, v in counts.items()),
                f"by_source totals for {repo}")
    for field, total in (("groups", "total_groups"), ("tokens", "generated_tokens"),
                         ("policy_tokens", "effective_policy_tokens"), ("effective_groups", "effective_groups")):
        if total in row:
            require(type(row[total]) is int and sum(s[field] for s in sources.values()) == row[total], total)
    return groups


def observe(item, group, step, rnd, in_window):
    correct = group["correct"]
    first_draw = item["first_draw"] is None
    solved_before = item["first_success"] is not None
    event = dict(step=step, rollout_round=rnd, correct=correct, episodes=group["episodes"], scheduled=group["scheduled"])
    if first_draw:
        item["first_draw"] = event
    if correct and not solved_before:
        item["first_success"] = event
    if not in_window:
        return
    counts = item["window"]
    counts.update({k: group[k] for k in COUNTS})
    counts["scheduled_groups"] += int(group["scheduled"])
    if first_draw:
        counts["first_draw_groups"] += 1
        counts["first_draw_solved_tasks"] += int(correct > 0)
        counts["first_draw_correct"] += correct
    if solved_before:
        counts["after_first_success_groups"] += 1
        counts["repeat_success_groups"] += int(correct > 0)
        counts["repeat_correct"] += correct
    elif correct:
        counts["first_success_groups"] += 1
        counts["first_success_correct"] += correct
    passed = group["public_pass_after_edit"]
    joint = group["first_public_pass_after_edit_correct"]
    later = passed - group["first_public_pass_after_edit"]
    counts["public_pass_correct_min"] += max(joint, passed + correct - group["episodes"])
    counts["public_pass_correct_max"] += min(correct, joint + later)


def read_window(metrics, tasks, demos, instances, start, end):
    history = first = last = previous = None
    updates = 0
    for row in records(metrics):
        step, rnd, updated = row["step"], row["rollout_round"], row["updated"]
        require(type(step) is int and step >= 0 and type(rnd) is int and rnd > 0
                and type(updated) is int and updated in (0, 1), "training round")
        if previous is not None:
            require((step, rnd) == (previous[0] + updated, previous[1] + 1), f"step or rollout order at round {rnd}")
        if step > end:
            break
        previous = step, rnd
        if "practice" not in row["curriculum"]:
            require(history is None and step < start, f"missing practice at round {rnd}")
            continue
        if history is None:
            history = dict(step=step, rollout_round=rnd)
        if step >= start:
            if first is None:
                first = rnd
            last = rnd
            updates += updated
        try:
            for group in git_groups(row, tasks, demos):
                observe(instances[group["task_id"]], group, step, rnd, step >= start)
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError(f"round {rnd}: {exc}") from exc
    require(updates == end - start + 1, "incomplete step window")
    return dict(start_step=start, end_step=end, first_round=first, last_round=last,
                rounds=last - first + 1, updates=updates, practice_history_start=history)


def summarize(items):
    counts = Counter(dict.fromkeys(COUNTS + DERIVED, 0))
    for item in items:
        counts.update(item["window"])
    return dict(available_tasks=len(items), sampled_tasks=sum(i["window"]["groups"] > 0 for i in items),
                solved_tasks=sum(i["window"]["correct"] > 0 for i in items),
                demo_records=sum(i["demo_records"] for i in items), **counts)


def analyze(train_dir: Path, manifest: Path, metrics: Path, start_step: int, end_step: int) -> dict:
    require(type(start_step) is int and type(end_step) is int and 0 < start_step <= end_step, "step range")
    try:
        tasks, demos = inventory(train_dir, manifest)
        demo_repos = {tasks[uid]["source_dataset"] for uid in demos}
        instances = {}
        for uid, task in sorted(tasks.items()):
            repo = task["source_dataset"]
            cohort = "demonstrated"
            if uid not in demos:
                cohort = "undemonstrated_seen_repo" if repo in demo_repos else "undemonstrated_new_repo"
            instances[uid] = dict(template_id=task["template_id"], source_dataset=repo, cohort=cohort,
                                  demo_records=demos[uid], first_draw=None, first_success=None,
                                  window=Counter(dict.fromkeys(COUNTS + DERIVED, 0)))
        window = read_window(metrics, tasks, demos, instances, start_step, end_step)
    except (KeyError, TypeError, AttributeError) as exc:
        raise ValueError(f"missing or malformed input field: {exc}") from exc

    items = list(instances.values())
    names = ("demonstrated", "undemonstrated_seen_repo", "undemonstrated_new_repo")
    cohorts = {name: summarize([i for i in items if i["cohort"] == name]) for name in names}
    cohorts["all"] = summarize(items)
    cohorts["undemonstrated"] = summarize([i for i in items if not i["demo_records"]])
    by_source = {}
    for repo in sorted({i["source_dataset"] for i in items}):
        local = [i for i in items if i["source_dataset"] == repo]
        by_source[repo] = dict(demonstrated=summarize([i for i in local if i["demo_records"]]),
                               undemonstrated=summarize([i for i in local if not i["demo_records"]]))
    return dict(window=window, cohorts=cohorts, by_source=by_source, instances=instances)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--train-dir", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--metrics", type=Path, required=True)
    parser.add_argument("--start-step", type=int, required=True)
    parser.add_argument("--end-step", type=int, required=True)
    try:
        print(json.dumps(analyze(**vars(parser.parse_args())), indent=2, allow_nan=False))
    except (OSError, ValueError) as error:
        parser.error(str(error))
