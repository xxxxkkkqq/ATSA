# SPDX-License-Identifier: Apache-2.0
"""Score unseen prompt text and a fixed Python snapshot by causal teacher forcing.

Pass --checkpoint DIR or --compare BEFORE.json AFTER.json, plus --code-root DIR
and --output NEW.json. A checkpoint with --preflight verifies the corpus and
weights on CPU. HLE contributes the written question only, including for items
requiring an image. These likelihoods measure text prediction, not exam scores.
"""

from __future__ import annotations

import argparse
from collections import defaultdict
from dataclasses import dataclass
import json
import math
import os
from pathlib import Path
import re
import sys
import unicodedata

import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.dataset as ds
import pyarrow.json as paj
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src import omni_core, omni_substep_moe, omni_triton_kernels, runtime_config as runtime
from src.core import blocks, ce_loss, memory, sweep1, sweep2
from src.rl_v3 import objectives, rollout
from src.rl_v3.evaluation import _digest, _sha256
from tools.build_verified_rl_admission import _math_tokenizer
from tools.eval_advanced_math import _check_label, checkpoint_identity
from tools.eval_target_shift import publish


CONTEXT = 4096
STRIDE = 2048
HLE_REVISION = "5a81a4c7271a2a2a312b9a690f0c2fde837e4c29"
HLE_SHA = "6d0ee0602e8aea6b159509577e884f48ecac7b8e3f6822a35f51335a446c726a"
CATEGORIES = {"Math", "Physics", "Computer Science/AI", "Engineering"}
PREPARED = {
    "matharena_2026": (644, "2bb1e0991c145dc63f9767ae904f07052b1e3dbe494ff3e004f97921b8489372"),
    "livecodebench_v5_v6": (154, "2c0a34249178a21fa4f3ffcbd91bdeb329fe7739d8b7229f5fbc09f60ada7f5e"),
    "lean4_verina_2026": (81, "1f3ce585df062d7fb8cf7b1828bc1a5ddd2601f578551afbb4029947147b39b4"),
}
CODE_REVISION = "5da21b0c175ba16e3696a5b6dca33bad898f23cc"
CODE_FILES = {
    "tools/analyze_git_transfer.py": "00468c929dd42923112d5c19e93bb08bfe60db78c993faf4d0bff323959116a4",
    "tools/analyze_replay_exposure.py": "017594f03ce1d875e3de7be0f842632e5ef21f4c9fa5f105c444694dde7a9776",
    "tools/analyze_target_shift.py": "9401dcd02d217fc53dec4efae026e5eeaa24eab32f016f0458bf7ec9c59ab8ba",
    "tools/audit_dataset_levels.py": "ce2e07dea384d6f8aab01d9645eed55c0108aa610c937e199d4fa08283822988",
    "tools/eval_advanced_math.py": "cf9886230ad9ffd4b382e9e905957091dcd2b2dba960deff2c932cc0b3c17258",
    "tools/eval_atsa_skill_exam.py": "60ceab54b94c31f15911890090d99d0456e6d0998364ea58752d6c7ec3717b63",
    "tools/prepare_general_replay_filter.py": "b863ec0bf344a736e2b0b1eda3b4b2ea86f1b5c4b1dd8da73d3d232e66a90837",
    "tools/probe_atsa_cycles.py": "81e830087170e877db23bcc912e6ddbfa7cf8fc447f45b0f71495d94af43e351",
    "tools/probe_atsa_english.py": "238dda7129e329473a93e2f77e3caf716d989446d5eb1c13dfd26aa45b6767eb",
}


def hle_rows(directory):
    path = directory / "data/test-00000-of-00001.parquet"
    if (directory / "revision.txt").read_text().strip() != HLE_REVISION or _sha256(path) != HLE_SHA:
        raise ValueError("HLE revision or content differs")
    # Arrow projects a presence bit. No image, answer or rationale reaches the caller.
    columns = {key: ds.field(key) for key in ("id", "category", "question")}
    columns["visual"] = pc.coalesce(pc.binary_length(ds.field("image")) > 0, False)
    source = ds.dataset(path, format="parquet")
    selected = ds.field("category").isin(sorted(CATEGORIES))
    for batch in source.to_batches(columns=columns, filter=selected, use_threads=False):
        for row in batch.to_pylist():
            yield row["id"], row["question"], row["category"], row["visual"]


def prepared_rows(path, suite):
    # Use a projection even for JSONL. Leave the large nested test bundles and
    # reference answers out of the schema rather than constructing them in Python.
    fields = ["task_id", "prompt", "subset"]
    if suite == "livecodebench_v5_v6":
        fields.append("difficulty")
    schema = pa.schema([(field, pa.string()) for field in fields])
    stream = paj.open_json(
        path, read_options=paj.ReadOptions(block_size=1 << 26, use_threads=False),
        parse_options=paj.ParseOptions(explicit_schema=schema, unexpected_field_behavior="ignore"),
    )
    for batch in stream:
        for row in batch.to_pylist():
            if suite == "livecodebench_v5_v6" and row["difficulty"] != "hard":
                continue
            if suite == "lean4_verina_2026" and row["subset"] != "verina_advanced":
                continue
            yield row["task_id"], row["prompt"], row["subset"], None


def sources(benchmarks, code_root):
    yield "hle", 1603, hle_rows(benchmarks / "heldout-hle-20261226/hle")
    prepared = benchmarks / "prepared-v1"
    metadata = json.loads((prepared / "manifest.json").read_bytes())["suites"]
    for suite, (count, digest) in PREPARED.items():
        path = prepared / f"{suite}.jsonl"
        entry = metadata[suite]
        if entry["file"] != path.name or entry["sha256"] != digest or _sha256(path) != digest:
            raise ValueError(f"Invalid prepared snapshot for {suite}")
        yield suite, count, prepared_rows(path, suite)
    files = []
    for name, expected in CODE_FILES.items():
        path = code_root / name
        if _sha256(path) != expected:
            raise ValueError(f"Expected {name} from revision {CODE_REVISION}")
        files.append((name, path.read_bytes().decode("utf-8"), "python", None))
    yield "code", len(CODE_FILES), files


def encode(tok, suite, key, text, subset, visual):
    ids = tok.encode(text, add_special_tokens=False)
    canonical = unicodedata.normalize("NFC", text)
    decoded = tok.decode(ids, skip_special_tokens=False, clean_up_tokenization_spaces=False)
    if len(ids) < 2 or decoded != canonical:
        raise ValueError(f"Lossy encoding or insufficient context in {suite}")
    # Each symbol of an ordinary ByteLevel BPE token represents one byte,
    # even if that token ends partway through a Unicode code point.
    first = tok.convert_ids_to_tokens(ids[0])
    first_bytes = len(first.encode("utf-8")) if ids[0] in tok.all_special_ids else len(first)
    scored_bytes = len(canonical.encode("utf-8")) - first_bytes
    if scored_bytes <= 0:
        raise ValueError("Expected nonempty byte coverage")
    meta = dict(id_sha256=_digest([suite, key]), token_sha256=_digest(ids), suite=suite,
                subset=subset, visual=visual, targets=len(ids) - 1, scored_bytes=scored_bytes,
                first_bytes=first_bytes, normalized=decoded != text)
    return ids, meta


@dataclass(frozen=True)
class Window:
    doc: int
    inputs: list[int]
    targets: list[int]


def windows(doc, ids):
    """Each target follows its corresponding predictor. Include left context only once in loss."""
    start = 0
    while start < len(ids) - 1:
        end = min(len(ids) - 1, start + (STRIDE if start else CONTEXT))
        yield Window(doc, ids[max(0, end - CONTEXT):end], ids[start + 1:end + 1])
        start = end


def batches(documents):
    batch, used = [], 0
    for doc, ids in enumerate(documents):
        for window in windows(doc, ids):
            if used + len(window.inputs) > CONTEXT:
                yield batch
                batch, used = [], 0
            batch.append(window)
            used += len(window.inputs)
    if batch:
        yield batch


def flatten(batch):
    lengths, inputs, mask, targets = [], [], [], []
    for window in batch:
        lengths.append(len(window.inputs))
        inputs.extend(window.inputs)
        mask.extend([False] * (len(window.inputs) - len(window.targets)))
        mask.extend([True] * len(window.targets))
        targets.extend(window.targets)
    return lengths, torch.tensor(inputs), torch.tensor(mask), torch.tensor(targets)


def prepare(benchmarks, code_root):
    tok = _math_tokenizer()
    documents, records = [], []
    for suite, expected, rows in sources(benchmarks, code_root):
        previous = len(records)
        for row in rows:
            ids, info = encode(tok, suite, *row)
            documents.append(ids)
            records.append(info)
        if len(records) - previous != expected:
            raise ValueError(f"Incomplete coverage of {suite}")
    if len({row["id_sha256"] for row in records}) != len(records):
        raise ValueError("Duplicate document ID")
    protocol = dict(
        schema="atsa-skill-perplexity-v1", documents_sha256=_digest(records),
        hle_revision=HLE_REVISION, hle_sha256=HLE_SHA, code_revision=CODE_REVISION,
        source_sha256=CODE_FILES, prepared_sha256={k: v[1] for k, v in PREPARED.items()},
        tokenizer_sha256=_sha256(runtime.DONOR_DIR / "tokenizer.json"),
        tokenizer_config_sha256=_sha256(runtime.DONOR_DIR / "tokenizer_config.json"),
        evaluator_sha256=_sha256(Path(__file__)),
        implementation={module.__name__: _sha256(Path(module.__file__)) for module in
                        (blocks, ce_loss, memory, sweep1, sweep2, omni_core, omni_substep_moe,
                         omni_triton_kernels, rollout, objectives, runtime)},
        k_max=4, adaptive_eps=omni_core.DEFAULT_ADAPTIVE_STOP_EPS, context=CONTEXT, stride=STRIDE,
        formatting="raw-nfc", first_target=1, append_eos=False, no_grad=True,
        reduction="token_micro_nats", projection="bf16", logprobs="fp32",
    )
    if protocol["documents_sha256"] != "d7bbebc0da234cf8fcb0b52c48ec82034eac26141e871c669b1106af058d97c5":
        raise ValueError("Tokenized documents or byte counts differ from the frozen panel")
    return documents, records, protocol


def groups(records):
    grouped = defaultdict(list)
    for index, row in enumerate(records):
        suite, subset = row["suite"], row["subset"]
        grouped[suite].append(index)
        if suite == "hle":
            kind = "with_image" if row["visual"] else "text_only"
            grouped[f"hle/{kind}"].append(index)
            grouped[f"hle/{subset}/{kind}"].append(index)
        if suite != "code":
            grouped[f"{suite}/{subset}"].append(index)
    return grouped


def coverage(rows):
    return dict(documents=len(rows), targets=sum(r["targets"] for r in rows),
                scored_bytes=sum(r["scored_bytes"] for r in rows),
                normalized=sum(r["normalized"] for r in rows),
                max_document_tokens=1 + max(r["targets"] for r in rows))


def summarize(records):
    result = {}
    for group, indices in groups(records).items():
        rows = [records[i] for i in indices]
        totals = coverage(rows)
        if "nll" in records[0]:
            nll = math.fsum(row["nll"] for row in rows)
            loss = nll / totals["targets"]
            totals.update(nll=nll, log_ppl=loss, ppl=math.exp(loss),
                          bits_per_byte=nll / math.log(2) / totals["scored_bytes"])
        result[group] = totals
    return result


def batch_nll(engine, batch):
    lengths, ids, mask, targets = flatten(batch)
    weight = engine.core.embed_tokens.weight
    device = weight.device
    packed = blocks.build_packed_metadata(lengths, device)
    schedule = ce_loss.build_sweep2_schedule(packed, mask.to(device), target_mask_cpu=mask.numpy())
    hidden = engine.forward_packed(packed, schedule, input_ids=ids.to(device))
    logp = objectives.sharded_selected_logprobs_any(
        hidden[schedule.loss_subindices], targets.to(device), weight, shard_rows=512
    )
    return (-logp).tolist()


def score(documents, records, predict):
    losses = [[] for _ in records]
    counts = [0] * len(records)
    for step, batch in enumerate(batches(documents), 1):
        values = predict(batch)
        if any(not math.isfinite(v) or v < 0 for v in values):
            raise FloatingPointError("Invalid token negative log likelihood")
        offset = 0
        for window in batch:
            end = offset + len(window.targets)
            counts[window.doc] += len(window.targets)
            losses[window.doc].append(math.fsum(values[offset:end]))
            offset = end
        if offset != len(values):
            raise ValueError("Incorrect target count")
        if step % 25 == 0:
            print(f"[ppl] {step} batches", flush=True)
    if counts != [row["targets"] for row in records]:
        raise ValueError("Incomplete scoring coverage")
    return [dict(row, nll=math.fsum(loss)) for row, loss in zip(records, losses, strict=True)]


@torch.no_grad()
def evaluate(checkpoint, identity, documents, records, protocol):
    runtime.configure_torch(torch)
    device = torch.device(runtime.DEVICE)
    if device.type != "cuda":
        raise ValueError("Scoring requires CUDA. Use --preflight on CPU.")
    engine, features = rollout.load_and_configure_rl_v3_engine(
        checkpoint, device=device, gradient_checkpointing=False,
        default_num_loops=protocol["k_max"], early_stop_eps=protocol["adaptive_eps"],
    )
    if (checkpoint_identity(checkpoint) != identity or features["total_checkpoint_tensors"] != 414
            or features["language_tensors"] != 386
            or features["bridge_tensors_in_source"] != 28 or not features["has_loop_specialization"]):
        raise ValueError("Expected an intact 414-tensor RL v3 checkpoint or pilot")
    engine.eval().requires_grad_(False)
    return score(documents, records, lambda batch: batch_nll(engine, batch))


def make_report(identity, protocol, records, *, complete):
    fields = {"name", "step", "rollout_round", "model_sha256", "manifest_sha256"}
    if (not isinstance(identity, dict) or set(identity) != fields
            or not isinstance(identity["name"], str) or not identity["name"]
            or Path(identity["name"]).name != identity["name"]
            or type(identity["step"]) is not int or identity["step"] < 0):
        raise ValueError("Invalid checkpoint identity")
    rnd = identity["rollout_round"]  # Pilot exports have only a local step counter.
    if rnd is not None and (type(rnd) is not int or rnd < identity["step"]):
        raise ValueError("Invalid rollout round")
    _check_label(identity["name"], identity["step"], rnd)
    for key in ("model_sha256", "manifest_sha256"):
        if not isinstance(identity[key], str) or not re.fullmatch("[0-9a-f]{64}", identity[key]):
            raise ValueError(f"Invalid checkpoint {key}")
    report = dict(complete=complete, checkpoint=identity, protocol=protocol,
                  protocol_sha256=_digest(protocol), summary=summarize(records),
                  records=records, records_sha256=_digest(records))
    report["report_sha256"] = _digest(report)
    return report


def validate_report(report, protocol, expected):
    if not isinstance(report, dict) or report.get("complete") is not True:
        raise ValueError("Incomplete report")
    rows = report.get("records")
    if not isinstance(rows, list) or len(rows) != len(expected):
        raise ValueError("Record coverage mismatch")
    rebuilt = []
    for row, metadata in zip(rows, expected, strict=True):
        loss = row.get("nll") if isinstance(row, dict) else None
        if type(loss) is not float or not math.isfinite(loss) or loss < 0:
            raise ValueError("Invalid likelihood")
        rebuilt.append(dict(metadata, nll=loss))
    # Compare serialized values so bools and numbers cannot impersonate one another.
    reference = make_report(report.get("checkpoint"), protocol, rebuilt, complete=True)
    if _digest(reference) != _digest(report):
        raise ValueError("Checkpoint, protocol, records or summary differ")


def compare(before, after, protocol, expected):
    validate_report(before, protocol, expected)
    validate_report(after, protocol, expected)
    if any(before["checkpoint"][k] == after["checkpoint"][k] for k in ("model_sha256", "manifest_sha256")):
        raise ValueError("Use different checkpoint weights for paired comparisons")
    deltas = {}
    for group, indices in groups(expected).items():
        a, b = before["summary"][group], after["summary"][group]
        changes = [after["records"][i]["nll"] - before["records"][i]["nll"] for i in indices]
        deltas[group] = dict(
            before=a, after=b, delta_log_ppl=b["log_ppl"] - a["log_ppl"],
            ppl_ratio=b["ppl"] / a["ppl"], delta_bits_per_byte=b["bits_per_byte"] - a["bits_per_byte"],
            lower=sum(v < 0 for v in changes), higher=sum(v > 0 for v in changes),
            equal=changes.count(0.0),
        )
    return dict(complete=True, protocol_sha256=_digest(protocol), deltas=deltas,
                before=before["checkpoint"], after=after["checkpoint"],
                reports_sha256=[_digest(before), _digest(after)])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--checkpoint", type=Path)
    mode.add_argument("--compare", type=Path, metavar=("BEFORE", "AFTER"), nargs=2)
    parser.add_argument("--preflight", action="store_true")
    parser.add_argument("--code-root", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--benchmarks", type=Path, default=runtime.BENCHMARKS_ROOT)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.preflight and args.compare:
        parser.error("--preflight requires --checkpoint")
    if os.path.lexists(args.output):
        raise FileExistsError(args.output)
    for directory in (args.checkpoint, args.benchmarks, runtime.PARENTS_ROOT):
        if directory and args.output.resolve().is_relative_to(directory.resolve()):
            parser.error("Place reports outside model and benchmark directories")
    documents, records, protocol = prepare(args.benchmarks, args.code_root)
    if args.compare:
        before, after = (json.loads(path.read_bytes()) for path in args.compare)
        report = compare(before, after, protocol, records)
    else:
        identity = checkpoint_identity(args.checkpoint)
        if not args.preflight:
            records = evaluate(args.checkpoint, identity, documents, records, protocol)
        report = make_report(identity, protocol, records, complete=not args.preflight)
    publish(args.output, report)
    print(json.dumps(report.get("summary", report.get("deltas")), sort_keys=True))


if __name__ == "__main__":
    main()
