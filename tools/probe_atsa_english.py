# SPDX-License-Identifier: Apache-2.0
"""Paired English continuations from scratch, with and without ChatML.

Examples (add the local --reference-dir and --diff from probe_atsa_cycles.py):
python tools/probe_atsa_english.py --model RL --kind atsa --variants native project6 --output rl.json
python tools/probe_atsa_english.py --model BASE --kind hf --variants native project6 --output base.json
"""

from __future__ import annotations

import argparse
from dataclasses import asdict
import os
from pathlib import Path
import re
import sys

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src import rlvr_verifiers, runtime_config
from src.core.blocks import VOCAB
from src.phase_trainer_common import resolve_chat_stop_ids
from src.rl_v3.evaluation import _digest, _sha256
from tools import probe_atsa_cycles as cycles
from tools.build_verified_rl_admission import _math_tokenizer
from tools.eval_target_shift import publish
from tools.infer_omni_modal import serialize_prompt


EXPLANATIONS = (
    "Why does a cold bottle get wet on the outside on a humid day?",
    "Why can a metal spoon feel colder than a wooden one in the same room?",
    "How does moving a lamp closer to a book change the light on the page?",
    "Why do the stars seem to move across the night sky?",
    "How does padding help protect a parcel when it falls?",
    "Why does pressing a bicycle brake slow the wheel?",
    "Why does a pinch of salt dissolve faster in warm water when stirred?",
    "How can a tree shade a house in summer yet let sunlight through in winter?",
    "Why can the same cloud cast a larger shadow at different times of day?",
    "Why can a median describe a typical house price better than a mean?",
    "How can a small sample give a misleading picture of a large town?",
    "Why do surveyors measure the same distance more than once?",
    "What is a backup copy of a file for?",
    "How does a printed index help someone find a topic in a book?",
    "Why is it useful to label the axes of a graph?",
    "How does a map scale help a walker plan a journey?",
)

SHORT_ANSWERS = (
    ("The kiln runs after the mixer. Which runs first, kiln or mixer?", "mixer"),
    ("A teal scarf is under a red hat. What color is the hat?", "red"),
    ("Which weighs more, 900 g of rice or 1 kg of oats? Name the food.", "oats"),
    ("What is the opposite compass direction to west?", "east"),
    ("Which comes last alphabetically, raven, robin or rook?", "rook"),
    ("Which day comes two days after Wednesday?", "friday"),
    ("A train stops at Moss, Fern, then Cove. Name the second stop.", "fern"),
    ("In the sentence 'Lena packs a tent', what is the verb?", "packs"),
    ("Is 47 an odd or even number?", "odd"),
    ("Which month immediately precedes September?", "august"),
    ("What is the past tense of the verb swim?", "swam"),
    ("Which has more sides, a hexagon or a pentagon?", "hexagon"),
    ("Which item is edible, a pear, a brick or a coin?", "pear"),
    ("A bowl contains only plums. Is there an apple in the bowl? Answer yes or no.", "no"),
    ("In the list violet, amber, jade, which word has the fewest letters?", "jade"),
    ("A canoe is upstream of a raft. Which is farther downstream?", "raft"),
)

# Each entry is a small Python expression with its expected printed integer.
PROGRAMS = (
    ("14 - 3 * 2", "8"),
    ("(14 - 3) * 2", "22"),
    ("29 // 4", "7"),
    ("29 % 4", "1"),
    ("len(range(2, 13, 3))", "4"),
    ("sum(range(2, 13, 3))", "26"),
    ("[7, 16, 25, 34][-2]", "25"),
    ("sum([7, 16, 25, 34][::2])", "32"),
    ("max(2 ** 3, 3 ** 2)", "9"),
    ("abs(-13 + 2)", "11"),
    ("sum(i * i for i in range(4))", "14"),
    ("sum(i for i in range(10) if i % 3 == 0)", "18"),
    ("len({x % 5 for x in range(9)})", "5"),
    ("sorted([12, 3, 17, 4])[2]", "12"),
    ("min(7, 4) - max(7, 4)", "-3"),
    ("int('10110', 2) + 2", "24"),
)


def questions():
    for i, prompt in enumerate(EXPLANATIONS):
        yield "explain", i, f"{prompt} Answer in one short paragraph.", None
    for i, (prompt, answer) in enumerate(SHORT_ANSWERS):
        yield "word", i, f"{prompt} Answer with just one word.", answer
    for i, (code, answer) in enumerate(PROGRAMS):
        prompt = f"What integer does this Python 3 program print? Reply with just the integer.\nprint({code})"
        yield "python", i, prompt, answer


BATCH_SIZE = 16
FORMATS = ("plain", "chat")
BOUNDARY = re.compile(r"\r?\n[ \t]*(?:\r?\n|(?:Question|Q):)")


def prepare(tok):
    stops = sorted(resolve_chat_stop_ids(tok)[0])
    if len(stops) != 2:
        raise ValueError("Expected distinct end-of-text and end-of-message tokens")
    prompts = []
    for style in FORMATS:
        for group, i, question, answer in questions():
            if not question.isascii() or "<|" in question:
                raise ValueError("Unexpected characters in the prompt")
            text = (
                f"Question: {question}\nAnswer:"
                if style == "plain"
                else serialize_prompt(question)
            )
            ids = tok.encode(text, add_special_tokens=False)
            if not ids or tok.decode(ids, skip_special_tokens=False) != text:
                raise ValueError("Prompt did not round-trip")
            prompts.append(
                dict(
                    task=f"{group}-{i:02}",
                    group=group,
                    style=style,
                    question=question,
                    answer=answer,
                    input_ids=ids,
                )
            )
    if len({tuple(p["input_ids"]) for p in prompts}) != 96:
        raise ValueError("Expected 48 distinct inputs in each format")
    protocol = dict(
        schema="atsa-english-v1",
        batch=BATCH_SIZE,
        draws=1,
        temperature=0,
        generation_limit=cycles.GENERATION_LIMIT,
        stops=stops,
        tools=False,
        prompts_sha256=_digest(prompts),
        script_sha256=_sha256(Path(__file__)),
        cycles_sha256=_sha256(Path(cycles.__file__)),
        tokenizer_sha256=_sha256(runtime_config.DONOR_DIR / "tokenizer.json"),
    )
    return prompts, protocol


def first_paragraph(tok, text, ids):
    """Return the end offset, including a mixed punctuation/boundary token.

    Always slice original token IDs. Re-encoding generated text can change the
    segmentation and break an exact-token cycle. Ignore leading blank lines.
    """
    boundary = BOUNDARY.search(text, len(text) - len(text.lstrip()))
    if boundary is None:
        return text, len(ids), False
    first = text[: boundary.start()]
    for n in range(1, len(ids) + 1):
        if tok.decode(ids[:n], skip_special_tokens=False).startswith(first):
            return first, n, True
    raise ValueError("Failed to locate the initial response in its token stream")


def exact(text, group, expected):
    if group == "word":
        candidate = text.strip().lower().removesuffix(".")
        valid = re.fullmatch("[a-z]+", candidate) is not None
    elif group == "python":
        candidate = text.strip()
        valid = re.fullmatch("0|-?[1-9][0-9]*", candidate) is not None
    else:
        raise ValueError("Open-ended prose requires human review")
    return valid, valid and candidate == expected


def assess(tok, prompt, text, ids, closed):
    cycle = cycles.longest_cycle(ids)
    leak = rlvr_verifiers.has_explicit_cot_leak(text, ids)
    special = set(tok.all_special_ids)
    vocab_size = len(tok)
    control = any(i in special or i >= vocab_size for i in ids) or "\ufffd" in text
    nonempty = bool(text.strip())
    clean = closed and nonempty and not (cycle or leak or control)
    # A clean stop alone makes no claim about linguistic quality or correctness.
    result = dict(
        tokens=len(ids),
        closed=closed,
        nonempty=nonempty,
        leak=leak,
        control=control,
        cycle=asdict(cycle) if cycle else None,
        clean=clean,
    )
    if prompt["answer"] is not None:
        valid, correct = exact(text, prompt["group"], prompt["answer"])
        result.update(valid=clean and valid, correct=clean and correct)
    return result


def record(tok, prompt, generated, stops):
    if (
        not 0 < len(generated) <= cycles.GENERATION_LIMIT
        or any(type(i) is not int or not 0 <= i < VOCAB for i in generated)
        or any(i in stops for i in generated[:-1])
        or (len(generated) < cycles.GENERATION_LIMIT and generated[-1] not in stops)
    ):
        raise ValueError("Invalid generation boundaries")
    stopped = generated[-1] in stops
    ids = generated[:-1] if stopped else generated
    text = tok.decode(ids, skip_special_tokens=False)
    first, length, boundary = first_paragraph(tok, text, ids)
    full = assess(tok, prompt, text, ids, stopped)
    paragraph = assess(tok, prompt, first, ids[:length], True) if boundary else full
    return dict(
        task=prompt["task"],
        style=prompt["style"],
        group=prompt["group"],
        generated=generated,
        stop=generated[-1] if stopped else None,
        boundary=boundary,
        full=full,
        first=paragraph,
    )


def totals(records):
    out = dict(
        count=len(records),
        cuts=sum(row["stop"] is None for row in records),
        boundaries=sum(row["boundary"] for row in records),
    )
    for view in ("full", "first"):
        rows = [row[view] for row in records]
        scored = [row for row in rows if "correct" in row]
        keys = ("tokens", "closed", "nonempty", "leak", "control", "clean")
        out[view] = {key: sum(row[key] for row in rows) for key in keys}
        out[view].update(
            cycles=sum(row["cycle"] is not None for row in rows),
            scored=len(scored),
            valid=sum(row["valid"] for row in scored),
            correct=sum(row["correct"] for row in scored),
        )
    return out


def summarize(records):
    summary = {}
    for style in FORMATS:
        group = [r for r in records if r["style"] == style]
        summary[style] = dict(overall=totals(group))
        for name in ("explain", "word", "python"):
            summary[style][name] = totals([r for r in group if r["group"] == name])
    return summary


def atsa_settings(model_file, k):
    """Read the stored key convention, including the unwrapped language parent."""
    from safetensors import safe_open
    from src.rl_v3.rollout import parse_k_schedule
    from tools import eval_atsa_skill_exam as exam

    schedule, = parse_k_schedule(k)
    with safe_open(model_file, framework="pt") as source:
        prefix = "engine." if "engine.core.embed_tokens.weight" in source.keys() else ""
        if f"{prefix}core.embed_tokens.weight" not in source.keys():
            raise ValueError("Missing language backbone")
        if schedule.num_loops > 1 and f"{prefix}core.controller.loop_step_embed" not in source.keys():
            raise ValueError("Use --k 1 for a checkpoint without trained loop slots")
    settings = dict(k=k, num_loops=schedule.num_loops, early_stop_eps=schedule.early_stop_eps,
                    precision_loader_sha256=_sha256(Path(exam.__file__)))
    return settings, prefix


def atsa_preflight_weights(model_file, prefix):
    from safetensors import safe_open

    with safe_open(model_file, framework="pt") as source:
        return {
            i: source.get_tensor(f"{prefix}core.procedure.{i}.mlp.down_proj.weight").clone()
            for i in cycles.REFERENCE
        }


@torch.no_grad()
def run(args):
    tok = _math_tokenizer()
    prompts, protocol = prepare(tok)
    stops = protocol["stops"]
    if args.kind == "hf":
        from transformers import AutoTokenizer

        model_file = cycles.hf_shard(args.model)
        peer = AutoTokenizer.from_pretrained(str(args.model), local_files_only=True)
        if peer.get_vocab() != tok.get_vocab():
            raise ValueError("The model and probe token IDs do not match")
    else:
        model_file = args.model / "model.safetensors"
        settings, prefix = atsa_settings(model_file, args.k or "adaptive")
        protocol.update(settings)
    report = dict(
        protocol=protocol,
        protocol_sha256=_digest(protocol),
        prompts=prompts,
        model=args.model.name,
        kind=args.kind,
        model_sha256=_sha256(model_file),
        preflight=args.preflight,
        p50c_sha256=cycles.EDIT_SHA,
        variants={},
    )
    edits = cycles.read_edits(args.diff, args.reference_dir)
    if args.preflight:
        weights = (atsa_preflight_weights(model_file, prefix) if args.kind == "atsa"
                   else cycles.cpu_weights(model_file, args.kind))
    else:
        torch.manual_seed(20261228)
        model = cycles.load_model(args.model, args.kind)
        weights = cycles.get_weights(model, args.kind)
        report.update(torch_version=torch.__version__, gpu=torch.cuda.get_device_name())
        if args.kind == "atsa":
            from tools.eval_atsa_skill_exam import restore_router_precision

            model.sweep2_num_loops = protocol["num_loops"]
            model.sweep2_early_stop_eps = protocol["early_stop_eps"]
            report.update(k=model.sweep2_num_loops, eps=model.sweep2_early_stop_eps,
                          restored_fp32_biases=restore_router_precision(model, args.model))
    report["weights"] = cycles.inspect_weights(weights, edits)
    for variant in args.variants:
        with cycles.temporary_columns(weights, edits, variant) as norms:
            edited = {i: cycles.tensor_hash(weights[i]) for i in norms}
            result = dict(update_norm=norms, edited_sha256=edited)
            report["variants"][variant] = result
            if args.preflight:
                continue
            records = []
            for start in range(0, len(prompts), BATCH_SIZE):
                batch = prompts[start : start + BATCH_SIZE]
                ids = [p["input_ids"] for p in batch]
                outputs = cycles.greedy(model, args.kind, ids, stops)
                for prompt, generated in zip(batch, outputs, strict=True):
                    records.append(record(tok, prompt, generated, stops))
                print(f"[english] {variant} {len(records)}/{len(prompts)}", flush=True)
            result.update(
                records=records, records_sha256=_digest(records), summary=summarize(records)
            )
    if report["weights"] != cycles.inspect_weights(weights, edits):
        raise RuntimeError("Failed to restore the two projection matrices")
    if _sha256(model_file) != report["model_sha256"]:
        raise RuntimeError("Source checkpoint changed")
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--kind", choices=("hf", "atsa"), required=True)
    parser.add_argument("--k", choices=("1", "2", "4", "adaptive"), help="ATSA: use 1 before variable K")
    parser.add_argument("--reference-dir", type=Path, required=True)
    parser.add_argument("--diff", type=Path, required=True)
    arms = [a for a in cycles.ARMS if a not in cycles.ATSA_ONLY]
    parser.add_argument("--variants", choices=arms, nargs="+", default=["native"])
    parser.add_argument("--preflight", action="store_true")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.kind == "hf" and args.k:
        parser.error("--k is only valid for ATSA")
    if args.variants[0] != "native" or len(set(args.variants)) != len(args.variants):
        parser.error("Require native followed by distinct intervention arms")
    if args.kind != "hf" and "published" in args.variants:
        parser.error("Use project6 on ATSA")
    if os.path.lexists(args.output):
        parser.error("Provide a new report path")
    publish(args.output, run(args))
    print(f"Saved {args.output}")


if __name__ == "__main__":
    main()
