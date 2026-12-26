# SPDX-License-Identifier: Apache-2.0

"""Independent arithmetic and scripted CPU rollouts for the target-shift probe."""

from contextlib import closing
from fractions import Fraction
import hashlib
from itertools import product
import json
from pathlib import Path
import random
import re
import sys

import pytest
import torch

from src.rl_v3 import rollout
from src.rl_v3.envs import EpisodeEnvSession, SharedRLToolResources
from tests.test_rl_v3_behavior import _tool
from tests.test_rl_v3_evaluation import _TokenTape
from tools import eval_target_shift as probe


DATA_SHA = '53213ec9a31b6be82959f37c277d85c3d95968f05772e84a28594c015f1bac7e'


def _conditional(first, second, flagged_first, flagged_second):
    items = [(group, i < flagged)
             for group, size, flagged in [('a', first, flagged_first), ('b', second, flagged_second)]
             for i in range(size)]
    flagged_groups = [group for group, flagged in items if flagged]
    first_flags = [flagged for group, flagged in items if group == 'a']
    return Fraction(flagged_groups.count('a'), len(flagged_groups)), Fraction(sum(first_flags), first)


def _supply(stock, divisor, added, units, per_unit, scale):
    used = [Fraction(stock, divisor)] + [per_unit] * units
    return sum(used), (stock - sum(used) + added) / scale


def _schedule(x_max, y_max, extra, limit):
    within = [(x + extra) * y <= limit for x in range(1, x_max + 1) for y in range(1, y_max + 1)]
    return within.count(True), within.count(False)


def _springs(k1, k2, force):
    extension = Fraction(force, k1) + Fraction(force, k2)
    return force / extension, 100 * extension


def _configurations(n, states):
    counts = [0, 0]
    for config in product(range(states), repeat=n):
        counts[config.count(0) == n - 3] += 1
    return counts[1], Fraction(counts[1], sum(counts))


def _duration(last, start, denominator, time_per_step):
    # Solve E[i] = 1 + p E[i-1] + p E[i+1] + (1-2p) E[i] for all interior states.
    # E[0] = E[last] = 0. Eliminate the lower diagonal, then back-substitute.
    diagonal = [Fraction(2)] * (last - 1)
    rhs = [Fraction(denominator)] * (last - 1)
    for i in range(1, last - 1):
        diagonal[i] -= 1 / diagonal[i - 1]
        rhs[i] += rhs[i - 1] / diagonal[i - 1]
    expected = Fraction(0)
    for i in range(last - 2, start - 2, -1):
        expected = (rhs[i] + expected) / diagonal[i]
    return expected, expected * time_per_step


def reference_answers():
    return {
        'inspection-1': _conditional(84, 125, 21, 34),
        'inspection-2': _conditional(96, 142, 27, 39),
        'tank-1': _supply(1820, 7, 445, 13, 23, 1000),
        'tank-2': _supply(2310, 6, 275, 17, 38, 100),
        'recorder-1': _schedule(12, 9, 3, 46),
        'recorder-2': _schedule(14, 11, 2, 54),
        'springs-1': _springs(35, 91, 8),
        'springs-2': _springs(44, 77, 9),
        'microstates-1': _configurations(7, 5),
        'microstates-2': _configurations(8, 3),
        'walk_time-1': _duration(11, 4, 8, Fraction(35, 1000)),
        'walk_time-2': _duration(13, 5, 9, Fraction(42, 60)),
    }


def _fingerprint(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


class _TextTokens:
    """One token per turn or feedback segment, including the prompt."""

    eos_token = '<|im_end|>'
    eos_token_id = 1

    def __init__(self):
        self.texts = ['', '<|im_end|>', '</tool_call>']

    def convert_tokens_to_ids(self, text):
        return self.encode(text)[0]

    def encode(self, text, **kwargs):
        if text not in self.texts:
            self.texts.append(text)
        return [self.texts.index(text)]

    def decode(self, ids, *, skip_special_tokens=False):
        return ''.join(self.texts[i] for i in ids if not (skip_special_tokens and i == 1))


class _ScriptTape(_TokenTape):
    def logits(self):
        out = torch.zeros(len(self.active), 256)
        for i, row in enumerate(self.active):
            out[i, self.tape[row][self.position]] = 1
        return out


def test_questions_exact_labels_and_public_prompts():
    tok = _TextTokens()
    pairs, tasks, prompts = probe.prepare(tok)
    reference = reference_answers()
    assert hashlib.sha256(probe.DATA.read_bytes()).hexdigest() == DATA_SHA
    assert len(set(v for pair in reference.values() for v in pair)) == 24
    assert [p['pair_id'] for p in pairs] == list(reference)
    assert len(tasks) == len(prompts) == len(set(map(tuple, prompts))) == 24
    for i, (task, ids) in enumerate(zip(tasks, prompts, strict=True)):
        side, index = divmod(i, 12)
        pair = pairs[index]
        key = pair['pair_id']
        both = reference[key]
        gold = str(both[side])
        assert task['task_id'] == f'target_shift/{key}/{side}'
        assert task['ground_truth'] == pair['answers'][side] == gold
        assert task['verifier_payload'] == {'exact_fraction' if '/' in gold else 'exact_integer': True}
        text = tok.decode(ids)
        assert pair['scenario'] + ' ' + pair['questions'][side] in text
        assert pair['questions'][1 - side] not in text and key not in text
        for answer in both:
            assert not re.search(rf'(?<![0-9/]){answer}(?![0-9/])', text)


def _metrics(rows):
    # A generic retry needs a later success after feedback. Python retries separately
    # require a failed interpreter execution, even if a protocol error occurred earlier.
    left, right = rows[:12], rows[12:]
    pairs = list(zip(left, right, strict=True))
    errors = [r for r in rows if any(r['turn_had_error'][:-1])]
    recovered = [r for r in errors if any(
        error and 'ok' in r['turn_tool_status'][i+1:] for i, error in enumerate(r['turn_had_error']))]
    statuses = [s for r in rows for s in r['turn_tool_status']]
    return dict(
        episodes=len(rows), pairs=len(pairs), correct=sum(r['reward'] for r in rows),
        both_correct=sum(a['reward'] * b['reward'] for a, b in pairs),
        other_target=sum(r['other_target'] for r in rows),
        same_wrong=sum(a['reward'] == b['reward'] == 0 and a['submitted_value'] is not None
                       and a['submitted_value'] == b['submitted_value'] for a, b in pairs),
        valid_values=sum(r['submitted_value'] is not None for r in rows),
        tool_calls=sum(r['tool_calls'] for r in rows), generated_tokens=sum(sum(r['turn_token_counts']) for r in rows),
        tool_successes=statuses.count('ok'), tool_errors=statuses.count('error'),
        tool_rejections=statuses.count('rejected'), protocol_errors=sum(r['protocol_errors'] for r in rows),
        retry_opportunities=len(errors), retry_tool_successes=len(recovered),
        retry_successes=sum(r['reward'] for r in recovered), error_recoveries=sum(r['reward'] for r in errors),
        terminal_truncated=sum(r['turn_truncated'][-1] or r['budget_exhausted'] for r in rows),
        recovered_token_truncations=sum(any(r['turn_truncated'][:-1]) and not r['turn_truncated'][-1]
                                        and not r['budget_exhausted'] for r in rows),
        **{k: sum(r[k] for r in rows) for k in ('python_called', 'python_succeeded', 'python_failed',
                                               'python_retried', 'python_retry_succeeded')},
    )


def _script(actions, gold, other):
    # All tool actions in the test are distinct except explicitly repeated cuts.
    texts = {
        'good': gold, 'other': other, 'wrong': '-7', 'submit': _tool('submit_answer', answer=gold),
        'box': rf'\boxed{{{gold}}}', 'many': '3 or 4', 'leak': '<think>hidden</think>' + gold,
        'collapse': 'z' * 50 + rf'\boxed{{{gold}}}', 'cut': '<tool_call>cut', 'invalid': '<tool_call>bad',
        'fail': _tool('run_python', code='1/0'), 'name': _tool('python', code='print(missing)'),
        'ok': _tool('run_python', code='print(-7)'), 'empty': _tool('run_python', code=' '),
        'several': _tool('python', code='print(2, 3)'), 'lookup': _tool('search_knowledge', query='sum'),
    }
    terminal = actions[-1]
    prefix = actions[:-1]
    accepted = terminal in ('good', 'other', 'wrong', 'submit', 'box', 'many')
    final = gold if terminal == 'submit' else texts[terminal] if accepted else None
    value = {'good': gold, 'other': other, 'wrong': '-7', 'submit': gold, 'box': gold}.get(terminal)
    status = dict(fail='error', name='error', ok='ok', several='ok', lookup='ok',
                  empty='error', invalid='rejected', cut='none')
    rejected = terminal in status and terminal != 'cut'
    calls = [status[k] for k in prefix] + ['rejected' if rejected else 'none']
    python = dict(ok='single_value', several='other_output', fail='arithmetic', name='name')
    invoked = [i for i, k in enumerate(prefix) if k in python]
    successes = [i for i in invoked if actions[i] in ('ok', 'several')]
    failures = [i for i in invoked if i not in successes]
    recovered = any(i < j for i in failures for j in successes)
    comparable = bool(successes and actions[successes[-1]] == 'ok' and value is not None)
    match = comparable and value == '-7'
    expected = dict(
        final_answer=final, submitted_value=value, other_target=value == other, reward=int(value == gold),
        turn_tool_status=calls, tool_calls=sum(s in ('error', 'ok') for s in calls),
        turn_token_counts=[1] * len(actions), turn_truncated=[k == 'cut' for k in actions],
        turn_had_error=[s in ('error', 'rejected') or k in ('cut', 'leak') for s, k in zip(calls, actions)],
        budget_exhausted=rejected, protocol_errors=actions.count('invalid') + prefix.count('cut') + (terminal == 'cut'),
        python_results=[python.get(k) for k in prefix] + [None], python_called=bool(invoked),
        python_succeeded=bool(successes), python_failed=bool(failures),
        python_retried=any(i < j for i in failures for j in invoked), python_retry_succeeded=recovered,
        python_final_value_comparable=comparable, python_final_value_match=match,
        python_retry_answer_match=recovered and match,
        cot_leaked=terminal == 'leak', ended_on_tool_call=rejected or terminal == 'cut',
    )
    return [texts[k] for k in actions], expected


def test_paired_rollouts_against_literal_scripts(monkeypatch):
    outputs = {'1/0': ('ZeroDivisionError: zero', True), 'print(missing)': ('NameError: missing', True),
               'print(-7)': ('-7', False), 'print(2, 3)': ('2 3', False)}
    monkeypatch.setattr(EpisodeEnvSession, '_run_python_in_workspace', lambda self, code: outputs[code])
    rng = random.Random(52731)
    reference = reference_answers()
    fixed = [['good'], ['other'], ['wrong'], ['fail', 'ok', 'submit'], ['fail', 'name', 'wrong'],
             ['cut', 'cut', 'cut'], ['invalid', 'cut', 'box'], ['fail', 'ok', 'wrong'], ['leak'],
             ['collapse'], ['empty', 'invalid', 'cut', 'lookup', 'fail', 'ok'], ['many']]
    for trial in range(16):
        tok = _TextTokens()
        _, tasks, prompts = probe.prepare(tok)
        scripts, expected = [], []
        for i, task in enumerate(tasks):
            n = rng.randrange(6)
            actions = rng.sample(['ok', 'several', 'lookup', 'fail', 'name', 'invalid', 'empty', 'cut'], n)
            actions.append(rng.choice(['good', 'other', 'wrong', 'submit', 'many', 'box', 'leak', 'collapse']))
            if trial == 0:
                actions = fixed[i % 12]
            a, b = reference[task['pair_id']]
            script, result = _script(actions, *map(str, (a, b) if i < 12 else (b, a)))
            scripts.append([tok.convert_tokens_to_ids(t) for t in script])
            expected.append(result)
        cut_id = tok.convert_tokens_to_ids('<tool_call>cut')
        cache = _ScriptTape(scripts)
        monkeypatch.setattr(rollout, 'EngineDecodeCache', lambda *a, **kw: cache)
        with closing(SharedRLToolResources(max_workers=1, knowledge_db_path=None)) as resources:
            groups = rollout.rollout_multiplexed_wave(
                cache.engine, tok, tasks, resources, prompt_ids=prompts, dev=cache.device,
                group_size=1, max_turn_tokens=1, max_turns=6, max_episode_tokens=1024, max_truncation_retries=2,
                eos_ids=frozenset(range(256)) - {cut_id}, temperature=0.0, top_p=1.0, top_k=0,
                compute_decode_logprobs=False, collect_sampling_stats=False,
            )
            rows = [probe.record(tok, task, prompt, ep, resources)
                    for task, prompt, (ep,) in zip(tasks, prompts, groups, strict=True)]
        summary = probe.summarize(rows)
        for script, row, want in zip(scripts, rows, expected, strict=True):
            assert [turn['assistant'] for turn in row['turns']] == [tok.texts[i] for i in script]
            assert row['generated_sha256'] == _fingerprint(script)
            assert {k: row[k] for k in want} == want, script
        assert summary == _metrics(expected)
    with pytest.raises(ValueError):
        probe.summarize(rows[:-1] + rows[:1])


def test_exact_formats_and_full_submission():
    for text, value in [
        ('Final Answer: 1,031.', '1031'), (r'\boxed{\frac{21}{55}}', '21/55'),
        ('-9 / 22', '-9/22'), ('+21/55', '21/55'), ('1/4 kg', None), ('1/0', None), ('2/8', None),
        ('0.25', None), ('2\n1/4', None), (r'\boxed{1}\boxed{2}', None), ('3,4', None), ('', None),
    ]:
        assert probe.submitted_value(text) == value
    tok = _TextTokens()
    _, tasks, prompts = probe.prepare(tok)
    explanation = ' '.join(str(i * i) for i in range(160))
    answer = explanation + r' \boxed{21/55}'
    assert len(explanation) > 512
    token = tok.convert_tokens_to_ids(_tool('submit_answer', answer=answer))
    episode = dict(input_ids=prompts[0] + [token], target_mask=[False, True], turn_token_counts=[1],
                   turn_truncated=[False], turn_had_error=[False], turn_tool_status=['none'],
                   budget_exhausted=False, protocol_errors=0, tool_calls=0, mean_loops=4,
                   cot_leaked=False, ended_on_tool_call=False, reward=1, final_answer_text=answer[:512])
    row = probe.record(tok, tasks[0], prompts[0], episode, None)
    assert row['final_answer'] == answer and row['submitted_value'] == '21/55'
    for invalid in (dict(reward=0), dict(ended_on_tool_call=True), dict(turn_truncated=[True]),
                    dict(target_mask=[True, False]), dict(final_answer_text='21/55')):
        with pytest.raises(ValueError):
            probe.record(tok, tasks[0], prompts[0], {**episode, **invalid}, None)


def test_cli_fingerprints_and_waves_without_model_files(monkeypatch, tmp_path, capsys):
    # Only replace external resources. The CLI, decoding, tool state machine and graders run normally.
    checkpoint = tmp_path / 'checkpoint'
    checkpoint.mkdir()
    (checkpoint / 'manifest.json').write_text('{"step": 37}')
    (checkpoint / 'model.safetensors').write_bytes(b'fixture')
    knowledge = tmp_path / 'knowledge'
    knowledge.write_bytes(b'index')
    monkeypatch.setattr(probe.runtime, 'KNOWLEDGE_DB', knowledge)
    monkeypatch.setattr(probe.runtime, 'DEVICE', 'cpu')
    monkeypatch.setattr(probe.runtime, 'configure_torch', lambda _: None)
    monkeypatch.setattr(probe, 'load_and_configure_rl_v3_engine', lambda *a, **kw: (torch.nn.Identity(), {}))
    monkeypatch.setattr(probe.AutoTokenizer, 'from_pretrained', lambda *a, **kw: _TextTokens())
    monkeypatch.setattr(rollout, 'EngineDecodeCache', lambda *a, **kw: _ScriptTape([[1]] * 12))
    reports = []
    for i in range(2):
        output = tmp_path / f'{i}.json'
        monkeypatch.setattr(sys, 'argv', ['probe', '--checkpoint', str(checkpoint), '--output', str(output)])
        probe.main()
        result = json.loads(output.read_bytes())
        assert result['complete'] and result['checkpoint']['step'] == 37
        assert result['checkpoint']['model_sha256'] == hashlib.sha256(b'fixture').hexdigest()
        assert json.loads(capsys.readouterr().out.splitlines()[-1]) == result['summary']
        rows, protocol = result['records'], result['protocol']
        assert len(rows) == 24 and result['summary']['valid_values'] == result['summary']['same_wrong'] == 0
        assert [r['target'] for r in rows] == [0] * 12 + [1] * 12
        assert protocol['task_ids'] == [r['task_id'] for r in rows]
        assert protocol['seed'] == 20261225 and protocol['wave_size'] == 12
        assert protocol['decode']['temperature'] == 0 and protocol['decode']['group_size'] == 1
        assert protocol['dataset_sha256'] == DATA_SHA
        assert protocol['evaluator_sha256'] == hashlib.sha256(Path(probe.__file__).read_bytes()).hexdigest()
        assert protocol['knowledge_sha256'] == hashlib.sha256(b'index').hexdigest()
        assert protocol['prompt_sha256'] == _fingerprint([r['input_ids'][:r['prompt_tokens']] for r in rows])
        assert result['protocol_sha256'] == _fingerprint(protocol)
        reports.append((protocol, rows))
        with pytest.raises(SystemExit):
            probe.main()
        with pytest.raises(FileExistsError):
            probe.publish(output, {})
        assert json.loads(output.read_bytes()) == result
    assert reports[0] == reports[1]


def test_audit_rejects_numeric_variants(monkeypatch, tmp_path):
    pairs = json.loads(probe.DATA.read_bytes())
    for key in ('manifest.json', 'tokens.bin'):
        (tmp_path / key).write_bytes(b'test')
    corpus = [('train', 'This unrelated text contains numbers 5 and 8.')]
    monkeypatch.setattr(probe, 'corpus_texts', lambda *args: corpus)
    result = probe.audit(tmp_path, tmp_path, None, pairs)
    assert result['dataset_sha256'] == DATA_SHA
    assert result['records'] == {'train': 1} and result['masked_condition_hits'] == 0
    for pair in pairs:
        masked = re.sub(r'\d+', '305', pair['scenario'].upper())
        corpus[:] = [('cpt', 'Different preamble. ' + masked + ' Different question.')]
        with pytest.raises(ValueError, match=pair['pair_id']):
            probe.audit(tmp_path, tmp_path, None, pairs)
