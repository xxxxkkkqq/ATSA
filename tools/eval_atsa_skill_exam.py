# SPDX-License-Identifier: Apache-2.0
"""One greedy numeric short answer per English diagnostic item, no tools or retries.

python tools/eval_atsa_skill_exam.py --checkpoint DIR --preflight
python tools/eval_atsa_skill_exam.py --checkpoint DIR --output NEW.json [--k 2]
python tools/eval_atsa_skill_exam.py --kind hf --checkpoint DIR --format plain --output NEW.json

--per-module 10 gives a fixed, balanced 100-item subset with intact pairs.
Python and debugging questions measure reading/prediction, not sandbox recovery.
Both backends use the same donor IDs for chat and plain. The Instruct-only
hf-nothink condition uses its official, empty thinking prefix as a format control.
One HF intervention per report, with --arm, --reference-dir and --diff as in
probe_atsa_cycles.py. Evaluation never exports modified weights.
"""

from __future__ import annotations

import argparse
from collections import defaultdict
from hashlib import sha256
import json
import os
from pathlib import Path
import sys
import time
from types import SimpleNamespace

os.environ.setdefault("PYTORCH_ALLOC_CONF", "expandable_segments:True")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from safetensors import safe_open
import torch

from src import omni_decode, omni_source_decode, omni_sweep_decode, rlvr_verifiers
from src import runtime_config as runtime
from src.core.blocks import VOCAB
from src.phase_trainer_common import resolve_chat_stop_ids
from src.rl_v3 import objectives, rollout
from src.rl_v3.evaluation import _digest, _sha256
from tools import atsa_skill_exam as exam
from tools import probe_atsa_cycles as cycles
from tools.build_verified_rl_admission import _math_tokenizer
from tools.eval_advanced_math import checkpoint_identity
from tools.eval_target_shift import publish
from tools.infer_omni_modal import serialize_prompt


INSTRUCTION = (
    "Return only the final number. Use an integer for whole numbers, otherwise a reduced "
    "fraction p/q. No units, code, or explanation."
)
THINK_IDS = (rlvr_verifiers.THINK_START_TOKEN_ID, rlvr_verifiers.THINK_END_TOKEN_ID)
PAIR_VARIANTS = {"equivalent": ("equation", "story"), "contrast": ("a", "b")}


def _exam_digest(rows):
    """Same canonical JSONL byte stream as atsa_skill_exam.publish()."""
    digest = sha256()
    for row in rows:
        line = json.dumps(row, sort_keys=True, separators=(",", ":"), allow_nan=False)
        digest.update((line + "\n").encode())
    return digest.hexdigest()


def select_tasks(tasks: list[dict], per_module: int) -> list[dict]:
    """Stratify by template with the same indices on both sides of each pair."""
    templates = defaultdict(list)
    for task in tasks:
        templates[task["module"], task["template_id"]].append(task["task_id"])
    if per_module not in range(10, 101, 10):
        raise ValueError("per-module size must be a multiple of ten in [10,100]")
    if len(templates) != 50 or any(len(ids) != 20 for ids in templates.values()):
        raise ValueError("Expected 50 templates, 20 items each")
    keep = set()
    for ids in templates.values():
        keep.update(sorted(ids)[:per_module // 5])
    selected = [task for task in tasks if task["task_id"] in keep]
    counts = defaultdict(int)
    for row in selected:
        counts[row["module"]] += 1
    if len(keep) != 10 * per_module or len(counts) != 10 or set(counts.values()) != {per_module}:
        raise ValueError("Duplicate IDs or unbalanced module counts")
    pairs = _pairs(selected)
    if len(pairs["equivalent"]) != per_module or len(pairs["contrast"]) != per_module // 2:
        raise ValueError("Wrong number of paired questions")
    return selected


def _pairs(rows: list[dict]) -> dict[str, list[tuple[dict, dict]]]:
    pairs = defaultdict(list)
    for row in rows:
        if row["pair_id"] is not None:
            pairs[row["pair_id"]].append(row)
    grouped = {kind: [] for kind in PAIR_VARIANTS}
    for key, group in pairs.items():
        members = {row["variant"]: row for row in group}
        kind = "equivalent" if "equation" in members else "contrast"
        variants = PAIR_VARIANTS[kind]
        if len(group) != 2 or set(members) != set(variants):
            raise ValueError(f"Broken pair {key}")
        left, right = (members[v] for v in variants)
        if (left["answer"] == right["answer"]) != (kind == "equivalent"):
            raise ValueError(f"Inconsistent pair answers for {key}")
        grouped[kind].append((left, right))
    return grouped


def prepare(tok, *, per_module: int, k: str, batch_size: int, max_new_tokens: int,
            style: str = "chat", peer=None):
    hf = peer is not None
    if hf and peer.get_vocab() != tok.get_vocab():
        raise ValueError("HF and ATSA vocabularies differ")
    bank = exam.make_exam()
    tasks = select_tasks(bank, per_module)
    prompts = []
    for task in tasks:
        # No answer, metadata or paired example is visible to the model.
        question = task["prompt"]
        if task["split"] != "eval" or "<|" in question or rlvr_verifiers.has_explicit_cot_leak(question):
            raise ValueError(f"Invalid diagnostic item: {task['task_id']}")
        request = f"{question}\n\n{INSTRUCTION}"
        if style == "plain":
            text = f"Question: {request}\nAnswer:"
        elif style == "hf-nothink":
            text = peer.apply_chat_template(
                [{"role": "user", "content": request}], tokenize=False,
                add_generation_prompt=True, enable_thinking=False,
            )
            if text != serialize_prompt(request) + "<think>\n\n</think>\n\n":
                raise ValueError("Unexpected Qwen non-thinking prefix")
        else:
            text = serialize_prompt(request)
        ids = tok.encode(text, add_special_tokens=False)
        if not ids or tok.decode(ids, skip_special_tokens=False) != text:
            raise ValueError(f"Prompt failed round trip: {task['task_id']}")
        if hf and ids != peer.encode(text, add_special_tokens=False):
            raise ValueError(f"HF prompt IDs differ: {task['task_id']}")
        prompts.append(ids)
    if len(set(map(tuple, prompts))) != len(tasks):
        raise ValueError("Duplicate diagnostic prompts")
    eos, _ = resolve_chat_stop_ids(tok)
    protocol = dict(
        schema="atsa-skill-exam-direct-v2", instruction=INSTRUCTION, per_module=per_module,
        kind="hf" if hf else "atsa", format=style,
        draws=1, temperature=0.0, tools=False, max_new_tokens=max_new_tokens,
        batch_size=batch_size, seed=20261228,
        eos_ids=sorted(eos), blocked_ids=list(THINK_IDS),
        exam_sha256=_exam_digest(bank), subset_sha256=_exam_digest(tasks), prompt_sha256=_digest(prompts),
        tokenizer_sha256=_sha256(runtime.DONOR_DIR / "tokenizer.json"),
        evaluator_sha256=_sha256(Path(__file__)),
        sources={module.__name__: _sha256(Path(module.__file__)) for module in (
            exam, omni_decode, omni_source_decode, omni_sweep_decode, rollout, objectives, rlvr_verifiers,
        )},
    )
    if hf:
        import transformers

        protocol.update(transformers_version=transformers.__version__, logits_dtype="bf16_to_fp32",
                        padding_side="left", pad_token_id=min(eos), use_cache=True)
        protocol["sources"][cycles.__name__] = _sha256(Path(cycles.__file__))
        if style == "hf-nothink":
            protocol["chat_template_sha256"] = sha256(peer.chat_template.encode()).hexdigest()
    else:
        schedule, = rollout.parse_k_schedule(k)
        protocol.update(k=k, num_loops=schedule.num_loops, early_stop_eps=schedule.early_stop_eps,
                        logits_dtype="fp32", compact_interval=8)
    return tasks, prompts, protocol


def record(tok, task, prompt, generated, protocol, *, vocab_size=None):
    eos = protocol["eos_ids"]
    stops = eos + protocol["blocked_ids"]
    limit = protocol["max_new_tokens"]
    if (not 0 < len(generated) <= limit
            or any(type(t) is not int or not 0 <= t < VOCAB for t in generated)
            or any(t in stops for t in generated[:-1])
            or (len(generated) < limit and generated[-1] not in stops)):
        raise ValueError(f"Invalid decode boundaries for {task['task_id']}")
    stopped = generated[-1] in stops
    body = generated[:-1] if stopped else generated
    text = tok.decode(body, skip_special_tokens=False)
    leaked = rlvr_verifiers.has_explicit_cot_leak(text, generated)
    repeated = objectives.has_repetition_collapse(text)
    # Some tokenizers silently discard padded rows of the output vocabulary.
    if vocab_size is None:
        vocab_size = len(tok)
    unmapped = any(token >= vocab_size for token in body)
    accepted = generated[-1] in eos and not (leaked or repeated or unmapped)
    value = exam.parse_answer(text) if accepted else None
    correct = accepted and exam.grade(text, task["answer"])
    if correct != (value == task["answer"]):
        raise ValueError("Inconsistent diagnostic parser and scorer")
    return dict(
        task_id=task["task_id"], module=task["module"], template_id=task["template_id"],
        level=task["level"], pair_id=task["pair_id"], variant=task["variant"],
        prompt=task["prompt"], answer=task["answer"], prompt_ids=prompt, generated_ids=generated,
        response=None if leaked else text, generated_tokens=len(generated), truncated=not stopped,
        cot_leaked=leaked, repeated=repeated, unmapped=unmapped, prediction=value,
        valid=value is not None, correct=correct,
    )


def _metrics(rows):
    counts = {key: sum(row[key] for row in rows) for key in (
        "correct", "valid", "truncated", "repeated", "cot_leaked", "unmapped", "generated_tokens",
    )}
    n = len(rows)
    return dict(n=n, **counts, accuracy=counts["correct"] / n, valid_rate=counts["valid"] / n)


def summarize(rows):
    summary = {"overall": _metrics(rows), "pairs": {}}
    for field in ("module", "level", "template_id"):
        groups = defaultdict(list)
        for row in rows:
            groups[row[field]].append(row)
        summary[f"by_{field}"] = {key: _metrics(group) for key, group in sorted(groups.items())}
    for kind, pairs in _pairs(rows).items():
        left_name, right_name = PAIR_VARIANTS[kind]
        summary["pairs"][kind] = {
            "n": len(pairs),
            "both_correct": sum(a["correct"] and b["correct"] for a, b in pairs),
            f"only_{left_name}": sum(a["correct"] and not b["correct"] for a, b in pairs),
            f"only_{right_name}": sum(b["correct"] and not a["correct"] for a, b in pairs),
            "both_wrong": sum(not a["correct"] and not b["correct"] for a, b in pairs),
            "both_valid": sum(a["valid"] and b["valid"] for a, b in pairs),
            "same_value": sum(a["valid"] and a["prediction"] == b["prediction"] for a, b in pairs),
        }
    return summary


def _collect(checkpoint, identity, tok, tasks, prompts, protocol, generate, features, started, device):
    batch = protocol["batch_size"]
    # len(fast_tokenizer) can rebuild the whole vocabulary. It is fixed for this run.
    vocab_size = len(tok)
    records = []
    for start in range(0, len(tasks), batch):
        inputs = prompts[start:start + batch]
        outputs = generate(inputs)
        for task, ids, tokens in zip(tasks[start:start + batch], inputs, outputs, strict=True):
            records.append(record(tok, task, ids, tokens, protocol, vocab_size=vocab_size))
        print(f"[skill-exam] {checkpoint.name} {len(records)}/{len(tasks)}", flush=True)
    return dict(
        complete=True, checkpoint=identity, protocol=protocol, protocol_sha256=_digest(protocol),
        features=features, records=records, records_sha256=_digest(records), summary=summarize(records),
        elapsed_s=time.monotonic() - started, peak_allocated_bytes=torch.cuda.max_memory_allocated(device),
    )


def restore_router_precision(engine, checkpoint):
    """The pre-CPT MoE exports stored FP32 substep biases. RL uses BF16 here."""
    restored = []
    if getattr(engine, "sweep2_moe", None) is None:
        return restored
    with safe_open(checkpoint / "model.safetensors", framework="pt") as source:
        names = set(source.keys())
        for i, block in enumerate(engine.sweep2_moe.blocks):
            name = f"sweep2_moe.blocks.{i}.substep_bias"
            key = name if name in names else f"engine.{name}"
            saved = source.get_tensor(key)
            if saved.dtype == torch.float32 and block.substep_bias.dtype == torch.bfloat16:
                exact = saved.to(device=block.substep_bias.device, copy=True)
                block.substep_bias = torch.nn.Parameter(exact, requires_grad=False)
                restored.append(key)
    return restored


@torch.no_grad()
def evaluate(checkpoint, identity, tok, tasks, prompts, protocol):
    started = time.monotonic()
    runtime.configure_torch(torch)
    torch.manual_seed(protocol["seed"])
    device = torch.device(runtime.DEVICE)
    engine, features = rollout.load_and_configure_rl_v3_engine(
        checkpoint, device=device, gradient_checkpointing=False,
        default_num_loops=protocol["num_loops"], early_stop_eps=protocol["early_stop_eps"],
    )
    restored = restore_router_precision(engine, checkpoint)
    if restored:
        features["restored_fp32_biases"] = restored
    if checkpoint_identity(checkpoint) != identity:
        raise ValueError("Checkpoint changed during load")
    engine.eval().requires_grad_(False)
    batch = protocol["batch_size"]
    limit = protocol["max_new_tokens"]
    stops = protocol["eos_ids"] + protocol["blocked_ids"]
    decoder = omni_decode.PersistentRolloutEngine(
        SimpleNamespace(engine=engine), max_batch_size=batch, max_sensory_groups=batch,
        max_seq_cap=max(map(len, prompts)) + limit, logits_dtype=protocol["logits_dtype"],
        buckets=(32, 16, 8), top_k=1,
    )

    def generate(inputs):
        return decoder.generate_grouped(
            inputs, group_size=1, max_new_tokens=limit, temperature=0.0, top_p=1.0,
            stop_ids=stops, compact_interval=protocol["compact_interval"],
        )

    return _collect(checkpoint, identity, tok, tasks, prompts, protocol, generate, features, started, device)


def _hf_identity(checkpoint):
    config = checkpoint / "config.json"
    text = json.loads(config.read_bytes())["text_config"]
    if (text.get("model_type") != "qwen3_5_text" or text.get("vocab_size") != VOCAB
            or text.get("hidden_size") != 1024 or text.get("num_hidden_layers") != 24):
        raise ValueError("Expected local Qwen3.5-0.8B")
    return dict(
        name=checkpoint.name, model_sha256=_sha256(cycles.hf_shard(checkpoint)),
        config_sha256=_sha256(config), tokenizer_sha256=_sha256(checkpoint / "tokenizer.json"),
        tokenizer_config_sha256=_sha256(checkpoint / "tokenizer_config.json"),
    )


def _hf_generate(model, inputs, protocol):
    from transformers import GenerationConfig

    stops = protocol["eos_ids"] + protocol["blocked_ids"]
    pad = protocol["pad_token_id"]
    width = max(map(len, inputs))
    device = next(model.parameters()).device
    padded = [[pad] * (width - len(ids)) + ids for ids in inputs]
    mask = [[0] * (width - len(ids)) + [1] * len(ids) for ids in inputs]
    config = GenerationConfig(
        max_new_tokens=protocol["max_new_tokens"], do_sample=False, num_beams=1, num_return_sequences=1,
        eos_token_id=stops, pad_token_id=pad, use_cache=True,
    )
    tokens = model.generate(
        input_ids=torch.tensor(padded, device=device), attention_mask=torch.tensor(mask, device=device),
        generation_config=config,
    )
    outputs = []
    for row in tokens[:, width:].tolist():
        end = next((i + 1 for i, token in enumerate(row) if token in stops), len(row))
        if any(token != pad for token in row[end:]):
            raise ValueError("Only HF padding may follow the first stop")
        outputs.append(row[:end])
    return outputs


def _preflight(identity, protocol, prompts):
    return dict(complete=False, preflight=True, checkpoint=identity, protocol=protocol,
                protocol_sha256=_digest(protocol), n=len(prompts), max_prompt_tokens=max(map(len, prompts)))


@torch.no_grad()
def _evaluate_hf(args, tok, tasks, prompts, protocol):
    checkpoint = args.checkpoint
    identity = _hf_identity(checkpoint)
    edits = {} if args.arm == "native" else cycles.read_edits(args.diff, args.reference_dir)
    started = time.monotonic()
    if args.preflight:
        weights = cycles.cpu_weights(cycles.hf_shard(checkpoint), "hf")
    else:
        torch.manual_seed(protocol["seed"])
        model = cycles.load_model(checkpoint, "hf")
        weights = cycles.get_weights(model, "hf")
    original = {i: cycles.tensor_hash(weight) for i, weight in weights.items()}
    if args.format == "hf-nothink":
        if (original != {i: pair[0] for i, pair in cycles.REFERENCE.items()}
                or protocol["chat_template_sha256"] != _sha256(checkpoint / "chat_template.jinja")):
            raise ValueError("Expected unmodified Instruct and its local chat template")
    intervention = dict(arm=args.arm, original_sha256=original)
    with cycles.temporary_columns(weights, edits, args.arm) as norms:
        if edits:
            intervention.update(p50c_sha256=cycles.EDIT_SHA, update_norm=norms,
                                edited_sha256={i: cycles.tensor_hash(weights[i]) for i in norms})
        if args.preflight:
            report = _preflight(identity, protocol, prompts)
        else:
            def generate(inputs):
                return _hf_generate(model, inputs, protocol)

            features = dict(model_class=type(model).__name__, torch_version=torch.__version__)
            report = _collect(checkpoint, identity, tok, tasks, prompts, protocol,
                              generate, features, started, next(model.parameters()).device)
    if original != {i: cycles.tensor_hash(weight) for i, weight in weights.items()}:
        raise RuntimeError("Failed to restore HF projections")
    if _hf_identity(checkpoint) != identity:
        raise RuntimeError("Source HF checkpoint changed during evaluation")
    return dict(**report, intervention=intervention)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--preflight", action="store_true", help="Validate the exam and weights on CPU")
    parser.add_argument("--per-module", type=int, choices=range(10, 101, 10), default=100)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--max-new-tokens", type=int, default=64)
    parser.add_argument("--k", choices=("1", "2", "4", "adaptive"), help="ATSA only, default adaptive")
    parser.add_argument("--kind", choices=("atsa", "hf"), default="atsa")
    parser.add_argument("--format", choices=("chat", "plain", "hf-nothink"), default="chat")
    parser.add_argument("--arm", choices=[a for a in cycles.ARMS if a not in cycles.ATSA_ONLY],
                        default="native", help="In-memory HF edit, published requires Instruct")
    parser.add_argument("--reference-dir", type=Path, help="Local Qwen3.5-0.8B Instruct")
    parser.add_argument("--diff", type=Path, help="Local p50c edit.npz")
    args = parser.parse_args()
    if args.kind == "hf" and args.k:
        parser.error("--k is only valid with --kind atsa")
    if args.kind == "atsa" and (args.format == "hf-nothink" or args.arm != "native"):
        parser.error("hf-nothink and in-memory edits require --kind hf")
    if args.arm != "native" and not (args.reference_dir and args.diff):
        parser.error("HF edits require --reference-dir and --diff")
    if not args.preflight and not args.output:
        parser.error("--output NEW.json is required for generation")
    if args.output and os.path.lexists(args.output):
        parser.error(f"refusing to overwrite {args.output}")
    if not 1 <= args.batch_size <= 64 or not 1 <= args.max_new_tokens <= 2048:
        parser.error("batch size must be 1..64 and generation limit must be 1..2048")
    tok = _math_tokenizer()
    peer = None
    if args.kind == "hf":
        from transformers import AutoTokenizer

        peer = AutoTokenizer.from_pretrained(str(args.checkpoint), local_files_only=True)
        if args.format == "hf-nothink" and not peer.chat_template:
            parser.error("hf-nothink requires the official Instruct chat template")
    tasks, prompts, protocol = prepare(
        tok, per_module=args.per_module, k=args.k or "adaptive", batch_size=args.batch_size,
        max_new_tokens=args.max_new_tokens, style=args.format, peer=peer,
    )
    if args.kind == "hf":
        report = _evaluate_hf(args, tok, tasks, prompts, protocol)
    else:
        identity = checkpoint_identity(args.checkpoint)
        manifest = json.loads((args.checkpoint / "manifest.json").read_bytes())
        if protocol["num_loops"] > 1 and not any(
            key.removeprefix("engine.") == "core.controller.loop_step_embed"
            for key in manifest["model"]["tensors"]
        ):
            parser.error("Use --k 1 for a checkpoint without trained loop slots")
        if args.preflight:
            report = _preflight(identity, protocol, prompts)
        else:
            report = evaluate(args.checkpoint, identity, tok, tasks, prompts, protocol)
        report["intervention"] = manifest.get("metadata", {}).get("cycle_intervention", {"arm": "native"})
    if args.output:
        publish(args.output, report)
    print(json.dumps(report["summary"]["overall"] if report["complete"] else report, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
