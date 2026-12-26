# SPDX-License-Identifier: Apache-2.0

"""Exercise replay publication with offline stand-ins for the tokenizer and sandbox writers."""

import json
import sys
from types import SimpleNamespace

import numpy as np
import pytest

from src.rl_v3.targeted_replay import PROGRAMMATIC_TEMPLATE, REPLAY_SCHEMA, TargetedReplay
from tools import prepare_targeted_replay as prepare
from tools import verified_rl_exact_tools, verified_rl_harness, verified_rl_repairs


FLAG = "--exact-tools-and-repairs"
CHECKED = dict(authoring=PROGRAMMATIC_TEMPLATE, generated_on="2026-12-26", tool_checked=True)
EXACT = {"sft_quantitative": 48, "cpt_quantitative": 24, "sft_science": 40, "cpt_science": 20}


def _labels(pool):
    return {"supervised_ranges": [[1, 3]]} if pool.startswith("sft_") else {}


@pytest.fixture
def release(tmp_path, monkeypatch):
    evaluation = tmp_path / "eval.jsonl"
    evaluation.write_text("{}\n")
    directory = tmp_path / "harness"
    directory.mkdir()
    pools = {}
    jobs = []
    tokens = []
    for name, size in prepare._HARNESS_SIZES.items():
        pools[name] = []
        for i in range(size):
            key = f"{name}-{i}"
            row = dict(sample_id=key, instance=key, source=name, offset=len(tokens), tokens=4, **_labels(name))
            if name in EXACT:
                row.update(template_id=f"math_tir.{name}.example", generated_on="2026-12-25", tool_checked=False)
            if (name == "sft_retry" and i < 108) or (name == "cpt_patch" and i < 54):
                kind = "ood_cpt" if name == "cpt_patch" else ("ood_clean", "ood_repair")[i // 54]
                spec = dict(protocol="json_function", os_persona="linux_posix")
                row.update(recovery_kind=kind, track="agentic_ood_harness", template_id="read",
                           generation={"seed": 20261225}, **spec, **CHECKED)
                task = dict(task_id=key, source_dataset=name, rl_track=row["track"], template_id="read",
                            generation=row["generation"], ood_harness=spec)
                jobs.append(("read", task, kind))
            pools[name].append(row)
            tokens.extend([len(tokens) + 1, 2, 3, 0])
    np.asarray(tokens, dtype=np.uint32).tofile(directory / "tokens.bin")
    manifest = dict(schema=REPLAY_SCHEMA, eos_id=0, seed=20261226, pools=pools,
                    eval_jsonl=str(evaluation), counts=prepare._pool_counts(pools))
    (directory / "manifest.json").write_text(json.dumps(manifest))
    tokenizer = SimpleNamespace(eos_token_id=0)
    monkeypatch.setattr(prepare.AutoTokenizer, "from_pretrained", lambda *args, **kwargs: tokenizer)
    monkeypatch.setattr(prepare, "validate_rl_tokenizer", lambda *args: None)
    monkeypatch.setattr(verified_rl_harness, "_select", lambda path: jobs)
    monkeypatch.setattr(verified_rl_exact_tools, "write_exact_tool_demos", _exact)
    monkeypatch.setattr(verified_rl_repairs, "write_repair_demos", _repairs)
    return directory


def _exact(release, base, tokenizer, write):
    for pool, count in EXACT.items():
        kind = "exact_tool" if pool.startswith("sft_") else "exact_check_cpt"
        for row in base.pools[pool][:count]:
            key = row["sample_id"]
            write(pool, row["source"], f"{kind}:{key}", [4, 5, 6, 0], instance=key, recovery_kind=kind,
                  original_source=row["source"], source_date=row["generated_on"], template_id=row["template_id"],
                  track="math_tir", **CHECKED, **_labels(pool))


def _repairs(release, base, tokenizer, write):
    for i in range(18):
        key = f"fix-{i}"
        for pool, kind in (("sft_edit", "git_first_fix"), ("cpt_patch", "git_patch")):
            write(pool, "github.com/example/project", f"recovery:{kind}:{key}", [7, 8, 9, 0], instance=key,
                  recovery_kind=kind, track="swe_workspace", template_id="example/project.repair.sample",
                  source_kind="upstream_git_fix", source_commit=f"{i:040x}", h2_eligible=True,
                  **CHECKED, **_labels(pool))


def _run(monkeypatch, output, *options):
    monkeypatch.setattr(sys, "argv", ["prepare_targeted_replay", "--eval-jsonl", str(output.parent / "eval.jsonl"),
                                      "--out-dir", str(output), *options])
    prepare.main()


def test_exact_cli_requires_explicit_harness_extension(tmp_path, monkeypatch, capsys):
    with pytest.raises(SystemExit) as exc:
        _run(monkeypatch, tmp_path / "invalid", FLAG)
    assert exc.value.code == 2 and "requires --extend-dir" in capsys.readouterr().err
    assert not list(tmp_path.iterdir())


def test_exact_cli_rejects_substituted_training_evaluation(release, tmp_path, monkeypatch):
    other = tmp_path / "other"
    other.mkdir()
    (other / "eval.jsonl").write_text('{"split":"eval"}\n')
    with pytest.raises(ValueError, match="same fixed evaluation"):
        _run(monkeypatch, other / "invalid", "--extend-dir", str(release), FLAG)
    assert not list(other.glob("invalid*"))


def test_exact_cli_appends_once_and_preserves_prefix(release, tmp_path, monkeypatch):
    output = tmp_path / "exact"
    with pytest.raises(ValueError, match="already contains harness"):
        _run(monkeypatch, output, "--extend-dir", str(release))
    _run(monkeypatch, output, "--extend-dir", str(release), FLAG)
    old = TargetedReplay(release, 0)
    new = TargetedReplay.restore(output, old.state_dict(), 0, extend=True)
    assert json.loads((output / "manifest.json").read_bytes())["seed"] == 20261226
    assert new.tokens.tobytes().startswith(old.tokens.tobytes())
    expected = {**EXACT, "cpt_patch": 18, "sft_edit": 18}
    for name, rows in old.pools.items():
        assert new.pools[name][:len(rows)] == rows
        assert len(new.pools[name]) == len(rows) + expected.get(name, 0)
    for options in ((), (FLAG,)):
        with pytest.raises(ValueError, match="already contains exact"):
            _run(monkeypatch, tmp_path / "duplicate", "--extend-dir", str(output), *options)
        assert not list(tmp_path.glob("duplicate*"))


@pytest.mark.parametrize("pool,change,error", [
    ("sft_retry", {"protocol": "xml_tag"}, "mismatched harness"),
    ("sft_science", {"tool_checked": True}, "invalid exact tool source"),
])
def test_exact_cli_rejects_changed_parent(release, tmp_path, monkeypatch, pool, change, error):
    path = release / "manifest.json"
    manifest = json.loads(path.read_bytes())
    manifest["pools"][pool][0].update(change)
    path.write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match=error):
        _run(monkeypatch, tmp_path / "invalid", "--extend-dir", str(release), FLAG)
    assert not list(tmp_path.glob("invalid*"))


@pytest.mark.parametrize("change,error", [
    ({"original_teacher": "gpt-6.3-astra"}, "invalid template provenance"),
    ({"source_commit": "f" * 40}, "must cover the same tasks"),
])
def test_exact_cli_cross_checks_patch_provenance(release, tmp_path, monkeypatch, change, error):
    def altered_repairs(release, base, tokenizer, write):
        def altered_write(pool, *args, **metadata):
            if pool == "cpt_patch":
                metadata.update(change)
            write(pool, *args, **metadata)

        _repairs(release, base, tokenizer, altered_write)

    monkeypatch.setattr(verified_rl_repairs, "write_repair_demos", altered_repairs)
    with pytest.raises(ValueError, match=error):
        _run(monkeypatch, tmp_path / "invalid", "--extend-dir", str(release), FLAG)
    assert not list(tmp_path.glob("invalid*"))
