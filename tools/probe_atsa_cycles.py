# SPDX-License-Identifier: Apache-2.0
"""Probe token cycles in recorded first actions without training or exporting a model.

Use the exact same token IDs for the ATSA, Qwen-Base and Qwen-Instruct forwards.
Measure conditional probabilities, not answer accuracy. Optional greedy probes end
at the first stop, without executing generated code. The two reference files are
local, SHA-pinned RL reports. The small, SHA-pinned upstream edit.npz is at
https://github.com/RikiyaT/lm_understand-logs/tree/4d09ba6d6a7e891dd8063974dfe81b3d78e3494f/exp8_math/runs/p50c/edit

project6-15 and project6-19 isolate the two layers. The shuffle arms permute
the selected output columns within each layer, leaving the associated input
channels in place. Only the random sign controls match the projection norms.
"""

from __future__ import annotations

import argparse
import ast
from collections import defaultdict
from contextlib import contextmanager
from dataclasses import asdict, dataclass
from hashlib import sha256
import json
from pathlib import Path
import re
from statistics import mean
import sys

import numpy as np
from safetensors import safe_open
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.rl_v3.envs import build_track_prompt_ids, parse_python_tool_call
from src.rl_v3.evaluation import _sha256
from tools.build_verified_rl_admission import _math_tokenizer

REPORTS = {
    "before-3646": "5ef6f45479b21c098b854c26cd3f299c5a6edce658816088ffd14ee4161287e7",
    "after-3903": "ad93f1952fb9a15154aa1373972de93bd63c7c2dd980bea4dc5dd4c07211af43",
}
EDIT_SHA = "e92a92aafd1f1068b4fd94aa0fbe081ba3ddea2047ee7bcac7161d861be299e7"
# BF16 tensor digests in the upstream p50c manifest, before and after the edit.
REFERENCE = {
    15: (
        "ef60d2c687bab19464dca9c8bfd7777e46ad226df0c9e25643b0bab04b5a1cca",
        "82e2d733ea64feaeb4af93a1e065641d3df98b494a8b7576ef2f52e90fe2ee53",
    ),
    19: (
        "638eedeb701b94aa861f4438e615c07ec6c60ee703db1bfee2de577bb6498c3e",
        "8ef3c61bc36af113ad58e89dbb0a4a14dcba5a45cb750c15ab515c82ddd12eb2",
    ),
}
ATSA_ONLY = ("k1", "k2", "k4", "no-memory")
SINGLE_LAYER = {"project6-15": 15, "project6-19": 19}
SHUFFLE = {"shuffle11": 11, "shuffle23": 23, "shuffle37": 37}
ARMS = (
    "native",
    *ATSA_ONLY,
    "published",
    "project1",
    "project6",
    "random11",
    "random23",
    "random37",
    *SINGLE_LAYER,
    *SHUFFLE,
)
GENERATION_LIMIT = 384
CACHE_TAIL = 32
NOVEL = (
    "A tower has 7 floors. Each floor has 11 lamps. Four lamps fail. How many still work?",
    "An air pump fills an empty bag at 9 litres per minute. It leaks 2 litres each minute. How many litres after 6 minutes?",
    "Choose two different integers from 1 to 13 inclusive. How many unordered pairs sum to 15?",
    "A board has 4 rows of 7 squares. Pick one square per row, all in distinct columns. How many choices?",
    "How many six-digit strings over 0, 1, 2 contain exactly two 0s, with the 0s not adjacent?",
    "In a permutation of the numbers 1 through 8, how many permutations have 3 before 4 and 4 before 7?",
    "A robot must travel 5 steps east and 3 north in any order. How many paths never take two consecutive north steps?",
    "A factory earns 13 dollars per working unit and loses 2 per broken one. With 9 units, at most 3 broken, find the worst total profit.",
)


@dataclass(frozen=True)
class Run:
    start: int
    length: int
    period: int


def longest_cycle(ids: list[int]) -> Run | None:
    """Longest span with four exact periods and >=128 tokens, ties by period then start."""
    values = np.asarray(ids)
    best = None
    if len(values) < 128:
        return None
    for period in range(1, min(256, len(values) // 4) + 1):
        # A true run of m equalities x[j] == x[j+p] covers m+p tokens.
        failed = np.flatnonzero(values[:-period] != values[period:])
        boundaries = np.concatenate(([-1], failed, [len(values) - period]))
        lengths = np.diff(boundaries) - 1 + period
        index = int(lengths.argmax())
        length = int(lengths[index])
        if length >= max(128, 4 * period) and (best is None or length > best.length):
            best = Run(int(boundaries[index]) + 1, length, period)
    return best


@dataclass(frozen=True)
class Probe:
    trace: str
    task: str
    first: list[int]
    prompt_length: int
    truncated: bool
    cycle: Run | None

    def spans(self) -> dict[str, range]:
        """Indices of the tokens being predicted. All forwards read logits one token earlier."""
        if self.cycle is None:
            if self.truncated:
                return {}
            middle = (self.prompt_length + len(self.first)) // 2
            return {"completed": range(middle, min(middle + 8, len(self.first)))}
        p = self.cycle.period
        start = self.prompt_length + self.cycle.start
        length = min(8, p)
        final = self.cycle.length // p - 1
        indices = {
            "pre": start - length,
            "one": start + p,
            "three": start + 3 * p,
            "late": start + final * p,
        }
        return {label: range(i, i + length) for label, i in indices.items()}

    def interrupted(self) -> list[int]:
        if self.cycle is None or self.cycle.start < self.cycle.period:
            raise ValueError("No complete pre-run assistant block")
        start = self.prompt_length + self.cycle.start
        p = self.cycle.period
        altered = self.first[:]
        altered[start + p : start + 2 * p] = self.first[start - p : start]
        if altered == self.first:
            raise ValueError("Interruption did not change the prefix")
        return altered

    def descriptor(self):
        return dict(
            trace=self.trace,
            task=self.task,
            prompt_length=self.prompt_length,
            generated=len(self.first) - self.prompt_length,
            truncated=self.truncated,
            cycle=asdict(self.cycle) if self.cycle else None,
        )


def read_probes(archive: Path) -> list[Probe]:
    probes = []
    for trace, digest in REPORTS.items():
        raw = (archive / f"{trace}.json").read_bytes()
        if sha256(raw).hexdigest() != digest:
            raise ValueError(f"Unexpected record bytes for {trace}")
        for row in json.loads(raw)["records"]:
            offset = row["prompt_tokens"]
            end = offset + row["turn_token_counts"][0]
            first = row["input_ids"][:end]
            cycle = longest_cycle(first[offset:])
            probes.append(
                Probe(trace, row["task_id"], first, offset, row["turn_truncated"][0], cycle)
            )
    return probes


def tensor_hash(tensor):
    if tensor.dtype != torch.bfloat16:
        raise ValueError("Expected a BF16 weight")
    return sha256(
        tensor.detach().cpu().contiguous().view(torch.uint16).numpy().tobytes()
    ).hexdigest()


def hf_shard(path):
    files = list(path.glob("*.safetensors"))
    if len(files) != 1:
        raise ValueError(f"Expected a single local Qwen safetensors shard in {path}")
    return files[0]


def hf_name(layer):
    return f"model.language_model.layers.{layer}.mlp.down_proj.weight"


@dataclass(frozen=True)
class Edit:
    columns: torch.Tensor
    direction: torch.Tensor
    edited: torch.Tensor
    reference: torch.Tensor
    diagnostics: dict


def recover_edit(base: torch.Tensor, edited: torch.Tensor) -> Edit:
    columns = (base != edited).any(dim=0).nonzero().flatten()
    original = base[:, columns].float()
    difference = original - edited[:, columns].float()
    left, singular, _ = torch.linalg.svd(difference.double(), full_matrices=False)
    direction = left[:, :1].float()
    projected = direction @ (direction.T @ original)
    fit = float((difference * projected).sum() / projected.square().sum())
    diagnostics = dict(
        columns=columns.tolist(),
        rank_one_energy=float(singular[0].square() / singular.square().sum()),
        fit=fit,
        residual_fraction=float((difference - fit * projected).norm() / difference.norm()),
    )
    return Edit(columns, direction, edited[:, columns], original, diagnostics)


def read_edits(diff: Path, reference_dir: Path) -> dict[int, Edit]:
    if _sha256(diff) != EDIT_SHA:
        raise ValueError("Unexpected upstream edit bytes")
    edits = {}
    with (
        np.load(diff, allow_pickle=False) as changes,
        safe_open(hf_shard(reference_dir), framework="pt") as weights,
    ):
        for i, (layer, (old_sha, new_sha)) in enumerate(REFERENCE.items()):
            base = weights.get_tensor(hf_name(layer))
            if tensor_hash(base) != old_sha:
                raise ValueError(f"Expected unmodified Qwen3.5-0.8B Instruct layer {layer}")
            edited = base.clone()
            index = torch.from_numpy(changes[f"t{i}_idx"]).long()
            edited.view(-1)[index] = torch.from_numpy(changes[f"t{i}_val"]).view(torch.bfloat16)
            if tensor_hash(edited) != new_sha:
                raise ValueError(f"p50c edited digest failed for layer {layer}")
            edits[layer] = recover_edit(base, edited)
    return edits


def propose(edit: Edit, local: torch.Tensor, arm: str) -> torch.Tensor:
    """Per-layer rank-one intervention, with a norm-matched reflected direction control."""
    if arm == "published":
        if not torch.equal(local.float(), edit.reference):
            raise ValueError("Published replacement requires exact matching Instruct weights")
        return edit.edited
    if arm not in ("project1", "project6") and arm not in ("random11", "random23", "random37"):
        raise ValueError(f"Not a projection arm: {arm}")
    axis = edit.direction
    coefficients = axis.T @ local.float()
    factor = 1 if arm == "project1" else 6
    if arm.startswith("random"):
        rng = torch.Generator().manual_seed(int(arm.removeprefix("random")))
        signs = torch.randint(2, axis.shape, generator=rng) * 2 - 1
        axis = axis * signs
    return (local.float() - factor * axis @ coefficients).to(local.dtype)


def shuffle_sources(edit: Edit, layer: int, arm: str) -> torch.Tensor:
    """Return absolute source column IDs in destination (edit.columns) order."""
    count = len(edit.columns)
    if count < 2:
        raise ValueError("A shuffle needs at least two columns")
    rng = np.random.Generator(np.random.PCG64([SHUFFLE[arm], layer]))
    # Uniform conditional on no fixed point, so every selected column moves.
    positions = np.arange(count)
    while True:
        order = rng.permutation(count)
        if (order != positions).all():
            return edit.columns[torch.from_numpy(order)]


@contextmanager
def temporary_columns(weights, edits, arm):
    """Only selected columns can change. Always restore them even if inference fails."""
    originals = {}
    norms = {}
    try:
        if arm not in ("native", *ATSA_ONLY):
            layers = (SINGLE_LAYER[arm],) if arm in SINGLE_LAYER else edits
            for layer in layers:
                edit = edits[layer]
                weight = weights[layer]
                if arm == "published" and tensor_hash(weight) != REFERENCE[layer][0]:
                    raise ValueError("Published edit applies only to the pinned Instruct layer")
                index = edit.columns.to(weight.device)
                saved = weight.index_select(1, index).cpu()
                if arm in SHUFFLE:
                    sources = shuffle_sources(edit, layer, arm).to(weight.device)
                    replacement = weight.index_select(1, sources).cpu()
                else:
                    replacement = propose(edit, saved, "project6" if arm in SINGLE_LAYER else arm)
                originals[layer] = (index, saved)
                norms[layer] = float((replacement.float() - saved.float()).norm())
                weight.index_copy_(1, index, replacement.to(weight.device))
                if arm == "published" and tensor_hash(weight) != REFERENCE[layer][1]:
                    raise ValueError("Published edit mismatch")
        yield norms
    finally:
        for layer, (index, saved) in originals.items():
            weight = weights[layer]
            weight.index_copy_(1, index, saved.to(weight.device))
            if not torch.equal(weight.index_select(1, index).cpu(), saved):
                raise RuntimeError(f"Failed to restore columns in layer {layer}")


def inspect_weights(weights, edits):
    out = {}
    for layer, edit in edits.items():
        weight = weights[layer]
        if weight.shape != (1024, 3584):
            raise ValueError("Unexpected down projection shape")
        local = weight.index_select(1, edit.columns.to(weight.device)).cpu().float()
        out[layer] = dict(
            sha256=tensor_hash(weight),
            column_cosine=float(
                torch.nn.functional.cosine_similarity(
                    local.double(), edit.reference.double(), dim=0
                ).mean()
            ),
            projection_norm=float((edit.direction.T @ local).norm()),
            reference_norm=float((edit.direction.T @ edit.reference).norm()),
        )
    return out


def forward_scores(model, kind, ids, positions):
    """Logits at selected predictor positions, with no incremental cache."""
    dev = next(model.parameters()).device
    tokens = torch.tensor(ids, dtype=torch.long, device=dev)
    select = torch.tensor(positions, dtype=torch.long, device=dev)
    if kind == "hf":
        result = model(tokens[None], logits_to_keep=select, use_cache=False)
        return result.logits[0].float()
    from src.omni_core import build_packed_metadata, build_sweep2_schedule

    packed = build_packed_metadata([len(ids)], dev)
    mask = torch.zeros_like(tokens, dtype=torch.bool)
    mask[select] = True
    schedule = build_sweep2_schedule(packed, mask)
    hidden = model.forward_packed(packed, schedule, input_ids=tokens)
    selected = hidden[schedule.loss_subindices]
    return torch.nn.functional.linear(selected, model.core.embed_tokens.weight).float()


def measure(logits, targets, stops):
    """All logit-derived quantities use the unrenormalized full vocabulary."""
    logp = logits.float().log_softmax(dim=-1)
    prob = logp.exp()
    rows = torch.arange(len(targets), device=logits.device)
    target = torch.tensor(targets, device=logits.device)
    stop_logits = logits[:, stops]
    best = logits.argmax(-1)
    measurements = (
        torch.stack(
            (
                prob[rows, target],
                -logp[rows, target],
                -(prob * logp).sum(-1),
                prob[:, stops].sum(-1),
                logits[rows, target] - stop_logits.amax(-1),
                (best == target).float(),
            ),
            dim=-1,
        )
        .mean(0)
        .tolist()
    )
    return dict(
        zip(
            ("prob", "nll", "entropy", "stop_prob", "stop_margin", "top1"),
            measurements,
            strict=True,
        )
    )


def score_spans(model, kind, tokens, spans, stops):
    # Duplicate spans (e.g. three == late for four copies) use the very same logits.
    positions = sorted({i - 1 for span in spans.values() for i in span})
    if not positions:
        return {}
    logits = forward_scores(model, kind, tokens[: positions[-1] + 1], positions)
    prediction = {position + 1: row for row, position in enumerate(positions)}
    results = {}
    for label, span in spans.items():
        used = logits[prediction[span.start] : prediction[span.stop - 1] + 1]
        results[label] = measure(used, tokens[span.start : span.stop], stops)
    return results


def aggregate(records):
    samples = defaultdict(list)
    for row in records:
        for label, values in row["scores"].items():
            samples[label].append(values)
    summary = {}
    for label, rows in samples.items():
        summary[label] = {key: mean(row[key] for row in rows) for key in rows[0]}
        summary[label]["count"] = len(rows)
    return summary


def inspect_probes(model, kind, probes, stops):
    records = []
    for probe in probes:
        spans = probe.spans()
        scores = score_spans(model, kind, probe.first, spans, stops)
        if probe.cycle:
            scores.update(
                score_spans(
                    model, kind, probe.interrupted(), {"interrupted": spans["three"]}, stops
                )
            )
        records.append(dict(trace=probe.trace, task=probe.task, scores=scores))
    return dict(records=records, summary=aggregate(records))


def check_cache(model, probes):
    from src.rl_v3.rollout import EngineDecodeCache

    dev = model.core.embed_tokens.weight.device
    rows = []
    cycles = [p for p in probes if p.cycle]
    for first in range(0, len(cycles), 4):
        batch = cycles[first : first + 4]
        offsets = [p.spans()["late"].start for p in batch]
        prefixes = [p.first[:i] for p, i in zip(batch, offsets, strict=True)]
        expected = [p.first[i] for p, i in zip(batch, offsets, strict=True)]
        # Recompute exactly up to the predictor, with no future tokens in memory.
        full = torch.cat([forward_scores(model, "atsa", ids, [len(ids) - 1]) for ids in prefixes])
        cache = EngineDecodeCache(model, max_new_tokens=CACHE_TAIL + 1)
        cache.prefill_grouped([ids[:-CACHE_TAIL] for ids in prefixes], 1)
        tail = torch.tensor([ids[-CACHE_TAIL:] for ids in prefixes], device=dev)
        for current in tail.unbind(1):
            cached = cache.step(current.contiguous()).float()
        for probe, target, a, b in zip(batch, expected, full, cached, strict=True):
            lp = a.log_softmax(-1)
            lq = b.log_softmax(-1)
            rows.append(
                dict(
                    trace=probe.trace,
                    task=probe.task,
                    target=target,
                    full=int(a.argmax()),
                    cached=int(b.argmax()),
                    full_prob=float(lp[target].exp()),
                    cached_prob=float(lq[target].exp()),
                    kl=float((lp.exp() * (lp - lq)).sum()),
                    max_abs=float((a - b).abs().max()),
                )
            )
    return dict(
        forced_tail=CACHE_TAIL,
        rows=rows,
        same_top1=sum(r["full"] == r["cached"] for r in rows),
        full_repeat=sum(r["full"] == r["target"] for r in rows),
        cached_repeat=sum(r["cached"] == r["target"] for r in rows),
        mean_kl=mean(r["kl"] for r in rows),
    )


def free_prompts(tok, probes):
    prompts = []
    for i, text in enumerate(NOVEL):
        task = dict(prompt=text, rl_track="math_tir", verifier_type="math")
        ids = build_track_prompt_ids(tok, task)
        prompts.append(("novel", str(i), ids, len(ids)))
    candidates = [p for p in probes if p.trace == "after-3903" and p.cycle]
    for index in np.linspace(0, len(candidates) - 1, 8, dtype=int):
        probe = candidates[index]
        end = probe.spans()["one"].start
        prompts.append(("seeded", probe.task, probe.first[:end], probe.prompt_length))
    return prompts


def greedy(model, kind, batch, stops):
    dev = next(model.parameters()).device
    if kind == "hf":
        from transformers import GenerationConfig

        pad = stops[0]
        width = max(map(len, batch))
        padded = [[pad] * (width - len(ids)) + ids for ids in batch]
        mask = [[0] * (width - len(ids)) + [1] * len(ids) for ids in batch]
        config = GenerationConfig(
            max_new_tokens=GENERATION_LIMIT,
            do_sample=False,
            eos_token_id=stops,
            pad_token_id=pad,
            use_cache=True,
        )
        tokens = model.generate(
            input_ids=torch.tensor(padded, device=dev),
            attention_mask=torch.tensor(mask, device=dev),
            generation_config=config,
        )
        outputs = []
        for row in tokens[:, width:].tolist():
            end = next((i + 1 for i, token in enumerate(row) if token in stops), len(row))
            outputs.append(row[:end])
        return outputs
    from src.rl_v3.rollout import EngineDecodeCache, _decode_batched_turn

    cache = EngineDecodeCache(model, max_new_tokens=GENERATION_LIMIT)
    logits = cache.prefill_grouped(batch, 1)
    generated, *_ = _decode_batched_turn(
        cache,
        logits,
        ep_budgets=[GENERATION_LIMIT] * len(batch),
        stop_ids=frozenset(stops),
        temperature=0.0,
        top_p=1.0,
        top_k=0,
        capture_snapshots=False,
        compute_logprobs=False,
        collect_sampling_stats=False,
        use_cuda_graph=False,
    )
    return generated


def action_type(text: str) -> str:
    """Syntactic classification only. Never evaluate generated code."""
    code = parse_python_tool_call(text)
    if code:
        try:
            tree = ast.parse(code)
        except (SyntaxError, ValueError, RecursionError):
            return "invalid"
        if tree.body:
            return "python_ast"
    if re.fullmatch(r"\\boxed\{[+-]?[0-9]+(?:/[1-9][0-9]*)?\}", text.strip()):
        return "boxed_number"
    return "invalid"


def free_generation(model, kind, tok, prompts, stops):
    results = []
    for first in range(0, len(prompts), 8):
        batch = prompts[first : first + 8]
        generated = greedy(model, kind, [row[2] for row in batch], stops)
        for (group, task, ids, offset), continuation in zip(batch, generated, strict=True):
            hit_stop = continuation[-1] in stops
            action = ids[offset:] + continuation
            if continuation[-1] in stops[:-1]:
                action = action[:-1]
            status = (
                action_type(tok.decode(action, skip_special_tokens=False)) if hit_stop else "cut"
            )
            cycle = longest_cycle(continuation)
            results.append(
                dict(
                    group=group,
                    task=task,
                    generated=continuation,
                    status=status,
                    cycle=asdict(cycle) if cycle else None,
                )
            )
    summary = {}
    for group in ("novel", "seeded"):
        rows = [row for row in results if row["group"] == group]
        summary[group] = dict(
            count=len(rows),
            cycles=sum(row["cycle"] is not None for row in rows),
            cuts=sum(row["status"] == "cut" for row in rows),
            syntax=sum(row["status"] in ("python_ast", "boxed_number") for row in rows),
        )
    return dict(rows=results, summary=summary)


def get_weights(model, kind):
    if kind == "hf":
        blocks = model.model.language_model.layers
        return {i: blocks[i].mlp.down_proj.weight for i in REFERENCE}
    return {i: model.core.procedure[str(i)].mlp.down_proj.weight for i in REFERENCE}


def cpu_weights(path, kind):
    with safe_open(path, framework="pt") as source:
        if kind == "hf":
            return {i: source.get_tensor(hf_name(i)).clone() for i in REFERENCE}
        return {
            i: source.get_tensor(f"engine.core.procedure.{i}.mlp.down_proj.weight").clone()
            for i in REFERENCE
        }


def load_model(path, kind):
    if kind == "hf":
        from transformers import Qwen3_5ForConditionalGeneration

        model = Qwen3_5ForConditionalGeneration.from_pretrained(
            str(path),
            dtype=torch.bfloat16,
            local_files_only=True,
            use_safetensors=True,
        )
        return model.eval().cuda()
    from src.rl_v3.rollout import load_and_configure_rl_v3_engine

    engine, _ = load_and_configure_rl_v3_engine(
        path, device=torch.device("cuda"), gradient_checkpointing=False
    )
    return engine.eval()


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--archive-dir", required=True, type=Path, help="Archived advanced-math reports"
    )
    parser.add_argument("--reference-dir", required=True, type=Path, help="Qwen3.5-0.8B Instruct")
    parser.add_argument("--diff", required=True, type=Path, help="Local p50c/edit/edit.npz")
    parser.add_argument(
        "--model", required=True, type=Path, help="Target ATSA or local Qwen3.5 checkpoint"
    )
    parser.add_argument("--kind", required=True, choices=("atsa", "hf"))
    parser.add_argument("--variants", choices=ARMS, default=["native"], nargs="+")
    parser.add_argument("--free", action="store_true", help="Also generate greedy first actions")
    parser.add_argument(
        "--cache-check", action="store_true", help="Compare native cached and full-prefix logits"
    )
    parser.add_argument(
        "--preflight", action="store_true", help="Inspect CPU tensors and inputs only"
    )
    parser.add_argument("--output", type=Path, required=True, help="New JSON path")
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Output already exists")
    if len(set(args.variants)) != len(args.variants) or args.variants[0] != "native":
        parser.error("Use native first, followed by zero or more distinct variants")
    if args.kind == "hf" and (args.cache_check or set(args.variants).intersection(ATSA_ONLY)):
        parser.error("Cache, K and memory arms are ATSA-only")
    if "published" in args.variants and args.kind != "hf":
        parser.error("Use project6 on ATSA (published is for Instruct only)")
    return args


@torch.no_grad()
def run(args):
    from src.omni_core import DEFAULT_ADAPTIVE_STOP_EPS

    tok = _math_tokenizer()
    stops = [
        tok.eos_token_id,
        tok.convert_tokens_to_ids("<|im_end|>"),
        tok.convert_tokens_to_ids("</tool_call>"),
    ]
    if len(set(stops)) != 3 or None in stops:
        raise ValueError("Unexpected stop token IDs")
    probes = read_probes(args.archive_dir)
    prompts = free_prompts(tok, probes)
    edits = read_edits(args.diff, args.reference_dir)
    model_file = hf_shard(args.model) if args.kind == "hf" else args.model / "model.safetensors"
    if args.kind == "hf":
        from transformers import AutoTokenizer

        hf_tok = AutoTokenizer.from_pretrained(str(args.model), local_files_only=True)
        ids = sorted(
            {i for p in probes for i in p.first}
            | {i for _, _, row, _ in prompts for i in row}
            | set(stops)
        )
        if hf_tok.convert_ids_to_tokens(ids) != tok.convert_ids_to_tokens(ids):
            raise ValueError("HF and ATSA token identities differ on probe tokens")
    for probe in probes:
        if probe.cycle:
            probe.interrupted()
    inputs = dict(
        schema="atsa-cycle-probe-v1",
        script_sha256=_sha256(Path(__file__)),
        model=args.model.name,
        kind=args.kind,
        model_sha256=_sha256(model_file),
        stop_ids=stops,
        source_sha256=REPORTS,
        p50c_sha256=EDIT_SHA,
        preflight=args.preflight,
        generation_limit=GENERATION_LIMIT,
        prompts=prompts,
        probes=[p.descriptor() for p in probes],
        directions={i: edit.diagnostics for i, edit in edits.items()},
        variants={},
    )
    if args.preflight:
        weights = cpu_weights(model_file, args.kind)
        model = None
    else:
        model = load_model(args.model, args.kind)
        weights = get_weights(model, args.kind)
        inputs.update(torch_version=torch.__version__, gpu=torch.cuda.get_device_name())
    inputs["weights"] = inspect_weights(weights, edits)
    memory = model.alpha if model is not None and args.kind == "atsa" else None
    for arm in args.variants:
        print(f"Running {arm}", flush=True)
        with temporary_columns(weights, edits, arm) as norms:
            result = dict(update_norm=norms)
            result["edited_sha256"] = {i: tensor_hash(weights[i]) for i in norms}
            if arm in SHUFFLE:
                result["source_columns"] = {
                    i: shuffle_sources(edits[i], i, arm).tolist() for i in norms
                }
            inputs["variants"][arm] = result
            if model is None:
                continue
            if args.kind == "atsa":
                fixed = arm in ("k1", "k2", "k4")
                model.sweep2_num_loops = int(arm[1]) if fixed else 4
                model.sweep2_early_stop_eps = 0.0 if fixed else DEFAULT_ADAPTIVE_STOP_EPS
                model.alpha = 0.0 if arm == "no-memory" else memory
                result.update(
                    k=model.sweep2_num_loops, eps=model.sweep2_early_stop_eps, alpha=model.alpha
                )
            result.update(inspect_probes(model, args.kind, probes, stops))
            if args.cache_check and arm == "native":
                result["cache"] = check_cache(model, probes)
            if args.free:
                result["free"] = free_generation(model, args.kind, tok, prompts, stops)
            print(json.dumps(result["summary"], allow_nan=False), flush=True)
    if inspect_weights(weights, edits) != inputs["weights"]:
        raise RuntimeError("MLP tensor restoration mismatch")
    return inputs


def main():
    args = parse_args()
    data = json.dumps(run(args), sort_keys=True, allow_nan=False) + "\n"
    with args.output.open("x") as stream:
        stream.write(data)
    print(f"Saved {args.output}")


if __name__ == "__main__":
    main()
