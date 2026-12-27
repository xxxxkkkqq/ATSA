# SPDX-License-Identifier: Apache-2.0

"""Replay a paired extension from a cursor on the second question of an older pair."""

import hashlib
import json

import numpy as np
import pytest

from src.rl_v3 import targeted_replay as replay
from src.rl_v3.targeted_replay import TargetedReplay
from tests.test_rl_v3_program_repair_schedule import POOL, _write_replay
from tests.test_rl_v3_replay_practice import GIT, QUANTITY, _fixture
from tests.test_verified_rl_program_admission import _episode
from tests.test_verified_rl_recovery import _Tokenizer


class _DiskTokenizer(_Tokenizer):
    """Use donor ChatML IDs and printable ASCII byte pieces without external weights."""

    _protocol = {
        "<|im_start|>": 248045, "<|im_end|>": 248046, "\n": 198, " ": 220,
        "system": 8678, "user": 846, "assistant": 74455, "tool": 13766,
        "<tool_call>": 248058, "</tool_call>": 248059,
    }

    def encode(self, text, add_special_tokens=False):
        ids = []
        for index in super().encode(text, add_special_tokens):
            piece = self.text[index]
            if piece in self._protocol:
                ids.append(self._protocol[piece])
            else:
                ids.extend(ord(char) - ord("!") for char in piece)
        return ids


def _seal(path, manifest):
    # Reproduce the on-disk format independently. Local evaluation paths can move.
    content = {k: v for k, v in manifest.items() if k not in ("content_sha256", "eval_jsonl")}
    canonical = json.dumps(content, sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode()
    manifest["content_sha256"] = hashlib.sha256(canonical + (path / "tokens.bin").read_bytes()).hexdigest()
    (path / "manifest.json").write_text(json.dumps(manifest))


@pytest.fixture
def extension(tmp_path):
    parent = _write_replay(tmp_path / "parent", 2)
    manifest = json.loads((parent / "manifest.json").read_bytes())
    manifest["pools"][POOL][0]["difficulty_tier"] = 1
    (parent / "manifest.json").write_text(json.dumps(manifest))
    old = TargetedReplay(parent, 0)
    old.cursors[POOL] = 5
    old.successors[POOL] = [4, 6, 3, 0, 5, 1, 7, 2]
    path = tmp_path / "child"
    path.mkdir()
    manifest["eval_jsonl"] = "eval.jsonl"
    tok = _DiskTokenizer()
    with (path / "tokens.bin").open("wb") as stream:
        stream.write((parent / "tokens.bin").read_bytes())
        for kind, number, failed in (("model_check", 0, (0,)), ("model_confirm", 4, ())):
            pair = f"atsa/model-check-20261227:tank:{number}"
            for target in (0, 1):
                ids, row = _episode(tok, kind, 4, failed, "wrong_model" if failed else None)
                if failed:
                    row["model_error"] = "undiluted_draw"
                instance = f"{pair}:{target}"
                row.update(source="atsa/model-check-20261227", instance=instance, sample_id=f"{kind}:{instance}",
                           offset=stream.tell() // 4, tokens=len(ids), template_id="math_tir.quantitative.tank",
                           pair_id=pair, target_index=target)
                manifest["pools"][POOL].append(row)
                stream.write(np.asarray(ids, dtype=np.uint32).tobytes())
    _seal(path, manifest)
    return old.state_dict(), path, manifest


def test_extension_packs_pairs_across_save_and_wraparound(extension, monkeypatch):
    state, path, manifest = extension
    manifest["eval_jsonl"] = "moved/eval.jsonl"
    (path / "manifest.json").write_text(json.dumps(manifest))
    stream = TargetedReplay.restore(path, state, 0, extend=True)
    # The old order is 5, 1, 6, 7, 2, 3, 0, 4. Insert after tails 5 and 2.
    rows = stream.pools[POOL]
    monkeypatch.setattr(replay, "REPLAY_LIMIT", 2048 + max(r["tokens"] for r in rows[8:]))
    for batch in ([5, 8], [9, 1], [6], [7], [2, 10], [11, 3], [0], [4]):
        _, selected = stream._take(POOL)
        assert selected == [rows[i] for i in batch]
        saved = stream.state_dict()
        stream = TargetedReplay.restore(None, saved, 0)
        assert stream.state_dict() == saved
    assert stream.cursors == state["cursors"]


def _reject_on_open_and_extend(path, state):
    with pytest.raises(ValueError):
        TargetedReplay(path, 0)
    with pytest.raises(ValueError):
        TargetedReplay.restore(path, state, 0, extend=True)


@pytest.mark.parametrize("damage", [
    "observation", "token", "pair_id", "instance", "sample_id", "missing_digest", "missing_error", "missing_close",
])
def test_rejects_corrupt_model_release_on_open_and_extend(extension, damage):
    state, path, manifest = extension
    first, second = manifest["pools"][POOL][8:10]
    if damage == "observation":
        first["supervised_ranges"][0][1] += 6  # Include the following tool header and its output.
    elif damage == "token":
        tokens = np.fromfile(path / "tokens.bin", dtype=np.uint32)
        # Change the boxed digit while preserving the structure and the old digest.
        tokens[first["offset"] + first["supervised_ranges"][-1][1] - 3] += 1
        tokens.tofile(path / "tokens.bin")
    elif damage == "pair_id":
        first[damage] = second[damage] = "other-scenario"
    elif damage == "missing_digest":
        del manifest["content_sha256"]
    elif damage == "missing_error":
        del first["model_error"]
    elif damage == "missing_close":
        first["supervised_ranges"][-1][1] -= 1
    else:
        first[damage] = second[damage]
    if damage in ("token", "missing_digest"):
        (path / "manifest.json").write_text(json.dumps(manifest))
    else:
        _seal(path, manifest)
    _reject_on_open_and_extend(path, state)


@pytest.mark.parametrize("change", [
    {"failure_ranges": []}, {"failure_tokens": []}, {"failure_origin": None}, {"model_error": None},
    {"error_type": "TypeError"}, {"turn_limit": 2048}, {"turn_limit": 1024.0}, {"direct_answer": 0},
])
def test_resealed_confirmation_requires_a_clean_draft(extension, change):
    state, path, manifest = extension
    manifest["pools"][POOL][-1].update(change)
    _seal(path, manifest)
    _reject_on_open_and_extend(path, state)


@pytest.mark.parametrize("token", [248056, 248057, 248076, 248044, 248320, 2**32 - 1])
def test_resealed_model_rejects_pad_eot_or_out_of_vocab_targets(extension, token):
    state, path, manifest = extension
    row = manifest["pools"][POOL][-1]
    ids = np.fromfile(path / "tokens.bin", dtype=np.uint32)
    ids[row["offset"] + row["supervised_ranges"][-1][0]] = token
    ids.tofile(path / "tokens.bin")
    _seal(path, manifest)
    _reject_on_open_and_extend(path, state)


@pytest.mark.parametrize("boundary,delta,expected,replacement", [
    (0, -2, "assistant", "tool"), (0, 1, "\n", " "), (1, -3, "\n", " "),
    (1, -1, "<|im_end|>", "."), (1, 0, "\n", " "), (1, 2, "tool", "assistant"),
])
def test_resealed_model_rejects_corrupt_chatml_even_with_intact_ranges(extension, boundary, delta, expected, replacement):
    state, path, manifest = extension
    row = manifest["pools"][POOL][8]
    position = row["offset"] + row["supervised_ranges"][0][boundary] + delta
    ids = np.fromfile(path / "tokens.bin", dtype=np.uint32)
    tok = _DiskTokenizer()
    assert [ids[position]] == tok.encode(expected)
    ids[position], = tok.encode(replacement)
    ids.tofile(path / "tokens.bin")
    _seal(path, manifest)
    _reject_on_open_and_extend(path, state)


def test_extension_rejects_equal_valued_float_in_parent_metadata(extension):
    state, path, manifest = extension
    manifest["pools"][POOL][0]["difficulty_tier"] = 1.0
    _seal(path, manifest)
    with pytest.raises(ValueError):
        TargetedReplay.restore(path, state, 0, extend=True)


@pytest.mark.parametrize("field", ["offset", "tokens", "start", "stop"])
@pytest.mark.parametrize("cast", [float, bool])
def test_legacy_bounds_require_integers(tmp_path, field, cast):
    path = _write_replay(tmp_path / "parent", 1)
    manifest = path / "manifest.json"
    data = json.loads(manifest.read_bytes())
    row = data["pools"][POOL][0]
    if field in ("offset", "tokens"):
        row[field] = cast(row[field])
    else:
        span = row["supervised_ranges"][0]
        index = 0 if field == "start" else 1
        span[index] = cast(span[index])
    manifest.write_text(json.dumps(data))
    with pytest.raises(ValueError):
        TargetedReplay(path, 0)


@pytest.mark.parametrize("kind", ["model_check", "model_confirm"])
def test_only_second_target_requests_practice_and_keeps_pending_git_first(tmp_path, kind):
    sampler, pools = _fixture(tmp_path)
    older, other = pools[POOL][:2]
    pair = [dict(other, recovery_kind=kind, sample_id=f"{kind}:{i}", target_index=i) for i in (0, 1)]
    pools[POOL].extend(pair)
    git = pools["sft_edit"][0]
    retry = dict(git, recovery_kind="git_contract_retry", sample_id="retry")
    direct = dict(git, recovery_kind="git_contract", sample_id="direct")
    pools["sft_retry"] = [retry]
    pools["sft_edit"].append(direct)
    practice = sampler.enable_replay_practice(pools)
    practice.record_sft([pair[0]])
    assert not practice.pending
    practice.record_sft([retry])
    saved = practice.state_dict()
    assert saved["pending"] == [[GIT, [git["template_id"]]]]
    restored = sampler.enable_replay_practice(pools, saved)
    restored.record_sft([older, pair[1]])
    assert restored.state_dict()["pending"] == saved["pending"] + [[QUANTITY, [other["template_id"]]]]
    direct_only = sampler.enable_replay_practice(pools)
    direct_only.record_sft([direct])
    assert direct_only.state_dict() == saved
