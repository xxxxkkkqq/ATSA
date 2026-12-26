# SPDX-License-Identifier: Apache-2.0

"""Recovery is supervised only after the actual runtime returns failure feedback."""

import ast
import re
from types import SimpleNamespace

import numpy as np
import pytest

from src.rl_v3.envs import EpisodeEnvSession, render_user_prompt_for_task, system_prompt_for_task
from src.sft_loss_mask import encode_assistant_only_episode
from tools.phase2b_sources import format_tool_call_block
from tools.verified_rl_arithmetic import convert_arithmetic
from tools.verified_rl_quantitative import quantitative_tasks
from tools.verified_rl_recovery import _eligible, _recovery, _unrolled_probe
from tools.verified_rl_science import science_tasks


class _Tokenizer:
    """Reversible tokens with atomic ChatML boundaries, no external weights."""

    def __init__(self):
        self.ids = {}
        self.text = []

    def convert_tokens_to_ids(self, token):
        if token not in self.ids:
            self.ids[token] = len(self.text)
            self.text.append(token)
        return self.ids[token]

    def encode(self, text, add_special_tokens=False):
        pieces = re.findall(r"<\|im_(?:start|end)\|>|</?tool_call>|\w+|[^\w]", text)
        return [self.convert_tokens_to_ids(token) for token in pieces]

    def decode(self, ids, **kwargs):
        return "".join(self.text[i] for i in ids)


def _base(tok, task, calls, final):
    messages = [
        ("system", system_prompt_for_task(task)),
        ("user", render_user_prompt_for_task(task)),
    ]
    for name, args in calls:
        messages.append(("assistant", format_tool_call_block(name, args)))
        messages.append(("tool", "discard old observation"))
    messages.append(("assistant", final))
    ep = encode_assistant_only_episode(tok, messages)
    row = {"offset": 0, "tokens": len(ep.input_ids), "supervised_ranges": ep.supervised_ranges}
    return row, SimpleNamespace(tokens=np.array(ep.input_ids))


@pytest.mark.parametrize("truncated", [True, False])
def test_math_recovery_after_cut_and_second_error(monkeypatch, truncated):
    tok = _Tokenizer()
    task = convert_arithmetic({
        "id": "ar2-1234567890abcdef", "skill": "linear_equation", "template_id": "linear_equation.p0",
        "instruction": "Solve for y: 3y + 4 = 2y + 6.", "level": 3, "answer_value": "2",
    })
    assert _eligible(task) and not _eligible({**task, "split": "eval"})
    if not truncated:
        task = convert_arithmetic({
            "id": "ar2-1234567890abcdef", "skill": "fraction_add_sub", "template_id": "fraction_add_sub.p0",
            "instruction": "Compute 1/2 + 3/2.", "level": 3, "answer_value": "2",
        })
    code = (
        "print(next(y for y in range(-5, 6) if 3*y+4 == 2*y+6))" if truncated
        else "from fractions import Fraction\nprint(Fraction(1,2)+Fraction(3,2))"
    )
    calls = [("run_python", {"code": code})]
    final = r"\boxed{2}"
    row, base = _base(tok, task, calls, final)
    executed = []

    def run(session, action):
        executed.append(action.arguments["code"])
        return ("2", False) if executed[-1] == code else ("NameError: missing import", True)

    monkeypatch.setattr(EpisodeEnvSession, "_execute_chatml_tool", run)
    episode, info = _recovery(task, row, base, tok, SimpleNamespace())
    text = tok.decode(episode.input_ids)
    assert "discard old observation" not in text
    if truncated:
        assert "single-turn token limit" in text and info["failure_tokens"] == [512]
        assert executed == [code]
    else:
        assert "Identical failing command repeated" in text
        assert executed == ["print(Fraction(1,2)+Fraction(3,2))"] * 2 + [code]
    for lo, hi in info["failure_ranges"]:
        assert not any(episode.target_mask[lo:hi + 1])
        assert tok.decode(episode.input_ids[lo:hi]).startswith("<tool_call>")
    labels = tok.decode([i for i, keep in zip(episode.input_ids, episode.target_mask) if keep])
    assert labels == format_tool_call_block(*calls[0]) + "<|im_end|>" + final + "<|im_end|>"


@pytest.mark.parametrize("clean", [True, False])
def test_workspace_recovers_in_place_and_never_sees_hidden_feedback(monkeypatch, clean):
    task = {
        "split": "train", "task_id": "fixture", "source_kind": "upstream_git_fix",
        "rl_track": "swe_workspace", "template_id": "fixture.module", "prompt": "Double x.",
        "h2_eligible": True, "source_date": "2026-12-01", "source_author_date": "2026-11-30",
        "source_mainline_date": "2026-12-02", "verifier_type": "code_test",
        "verifier_payload": {
            "starter_files": {"solution.py": "from impl import double", "impl.py": "def double(x): return x + 1"},
            "public_test_code": "assert double(0) == 0", "test_code": "hidden marker",
        },
    }
    assert _eligible(task)
    assert not _eligible({**task, "source_author_date": "2026-06-30"})
    calls = [
        ("read_file", {"path": "impl.py"}),
        ("edit_file", {"path": "impl.py", "old_text": "x + 1", "new_text": "2 * x"}),
        ("run_tests", {}),
    ]
    tok = _Tokenizer()
    row, base = _base(tok, task, calls, "Fixed double and verified the public example.")
    run_tool = EpisodeEnvSession._execute_chatml_tool
    public = []

    def execute(session, action):
        if action.name == "run_tests":
            fixed = "2 * x" in (session.workspace_dir / "impl.py").read_text()
            public.append(fixed)
            return ("passed", False) if fixed else ("AssertionError", True)
        return run_tool(session, action)

    monkeypatch.setattr(EpisodeEnvSession, "_execute_chatml_tool", execute)
    monkeypatch.setattr(EpisodeEnvSession, "check_workspace_modules", lambda session: session.tested_after_edit)
    ep, evidence = _recovery(task, row, base, tok, SimpleNamespace(), clean_repair=clean)
    assert public == ([False, True] if clean else [False, False, True])
    text = tok.decode(ep.input_ids)
    assert "hidden marker" not in text
    if clean:
        assert evidence["recovery_kind"] == "clean_repair"
        turns = text.partition("<|im_start|>assistant\n")[2]
        assert turns.index('"read_file"') < turns.index('"run_tests"') < turns.index('"edit_file"')
        lo, hi = evidence["failure_ranges"][0]
        assert tok.decode(ep.input_ids[lo:hi]) == format_tool_call_block("run_tests", {})
        assert not any(ep.target_mask[lo:hi + 1])
    labels = [tok.decode(ep.input_ids[lo:hi]) for lo, hi in ep.supervised_ranges]
    assert len(labels) == 4 and '"start_line"' in labels[0]
    assert labels[2] == format_tool_call_block("run_tests", {}) + "<|im_end|>"
    monkeypatch.setattr(EpisodeEnvSession, "check_workspace_modules", lambda session: False)
    with pytest.raises(ValueError, match="final verifier"):
        _recovery(task, row, base, tok, SimpleNamespace(), clean_repair=clean)


def test_unrolled_probes_use_public_inputs_and_stop_at_absorbing_boundaries():
    for tier in (2, 4):
        task = next(row for row in science_tasks(3) if row["source_id"].startswith(f"walk_time:{tier}:"))
        _, _, end, start, *_ = task["source_id"].split(":")
        probe = _unrolled_probe(task)
        assert probe == _unrolled_probe({"prompt": task["prompt"], "template_id": task["template_id"],
                                         "rl_track": task["rl_track"]})
        previous = int(start)
        for _, tick, value in ast.literal_eval(probe.partition("walks = ")[2]):
            if tick == 0:
                assert value == int(start)
            else:
                assert 0 < previous < int(end)
                assert abs(value - previous) in ((0, 1) if tier == 2 else (1,))
            previous = value

    for variant in (0, 1):
        task = next(row for row in quantitative_tasks(5) if row["source_id"].startswith(f"dryer:{variant}:"))
        probe = _unrolled_probe(task)
        _, _, power, standby, minutes, pause = task["source_id"].split(":")
        watts = [value for _, value in ast.literal_eval(probe.partition("samples = ")[2])]
        assert watts.count(int(power)) == (int(minutes) - int(pause)) * 60
        assert watts.count(int(standby)) == int(pause) * 60 * variant
