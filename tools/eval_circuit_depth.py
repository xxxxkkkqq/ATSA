# Copyright 2026 Keqin Xie
# SPDX-License-Identifier: Apache-2.0

"""Circuit-complexity & variable-K fixed-point evaluation suite for ATSA-RMS.

Generates three deterministic, depth-controlled symbolic/algebraic tasks that
separate fixed-depth TC^0 circuits from variable-depth K-step iterative circuits:
  1. carry_mod_chain: multi-digit carry & modular arithmetic chains (depth D)
  2. s5_word_problem: NC^1-complete S_5 non-abelian permutation composition (depth D)
  3. prolog_horn_chain: D-step symbolic Horn-clause / Prolog resolution
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
import random


@dataclass(frozen=True)
class CircuitTask:
    family: str
    depth: int
    prompt: str
    answer: str


def _compose_perm(p: tuple[int, ...], q: tuple[int, ...]) -> tuple[int, ...]:
    """Return (p o q)(i) = p[q[i]]."""
    return tuple(p[q[i]] for i in range(len(p)))


def generate_carry_mod_tasks(n: int, depth: int, seed: int = 101) -> list[CircuitTask]:
    rng = random.Random(seed + depth * 17)
    tasks: list[CircuitTask] = []
    for _ in range(n):
        mod = rng.choice([97, 101, 127, 251])
        x = rng.randint(10, mod - 1)
        ops = []
        cur = x
        for _ in range(depth):
            if rng.random() < 0.5:
                a = rng.randint(10, 99)
                ops.append(f"+ {a}")
                cur = (cur + a) % mod
            else:
                a = rng.randint(2, 9)
                ops.append(f"* {a}")
                cur = (cur * a) % mod
        expr = f"Start with x = {x}. Apply sequentially (mod {mod}): " + ", ".join(ops) + "."
        prompt = f"{expr}\nWhat is the final value of x? Answer with a single integer."
        tasks.append(CircuitTask("carry_mod_chain", depth, prompt, str(cur)))
    return tasks


def generate_s5_word_tasks(n: int, depth: int, seed: int = 202) -> list[CircuitTask]:
    """NC^1-complete S_5 permutation composition word problem."""
    rng = random.Random(seed + depth * 31)
    base = [0, 1, 2, 3, 4]
    tasks: list[CircuitTask] = []
    for _ in range(n):
        perms: list[tuple[int, ...]] = []
        acc = tuple(base)
        for _ in range(depth):
            p = list(base)
            rng.shuffle(p)
            pt = tuple(p)
            perms.append(pt)
            acc = _compose_perm(pt, acc)
        seq_str = " ; ".join(f"p{i+1}={list(p)}" for i, p in enumerate(perms))
        prompt = (
            f"Permutations on [0,1,2,3,4] act by p(v)[i] = p[v[i]]. "
            f"Starting from v0 = [0,1,2,3,4], apply in order: {seq_str}.\n"
            f"What is the final list? Answer in exact Python list format."
        )
        tasks.append(CircuitTask("s5_word_problem", depth, prompt, str(list(acc))))
    return tasks


def generate_prolog_horn_tasks(n: int, depth: int, seed: int = 303) -> list[CircuitTask]:
    """D-step Prolog Horn-clause resolution with distractors."""
    rng = random.Random(seed + depth * 53)
    tasks: list[CircuitTask] = []
    for idx in range(n):
        nodes = [f"p{i}" for i in range(depth + 3)]
        rng.shuffle(nodes)
        chain = nodes[: depth + 1]
        rules = [f"{chain[i+1]}(X) :- {chain[i]}(X)." for i in range(depth)]
        # Add 2 distractor rules
        rules.append(f"{nodes[-1]}(X) :- {nodes[-2]}(X).")
        rules.append(f"{nodes[-2]}(X) :- {chain[0]}(Y), fail.")
        rng.shuffle(rules)
        query_pos = (idx % 2 == 0)
        target_pred = chain[-1] if query_pos else nodes[-1]
        kb = f"{chain[0]}(a).\n" + "\n".join(rules)
        prompt = (
            f"Prolog knowledge base:\n{kb}\n"
            f"Query: ?- {target_pred}(a).\n"
            f"Does the query succeed? Answer strictly 'true' or 'false'."
        )
        tasks.append(CircuitTask("prolog_horn_chain", depth, prompt, "true" if query_pos else "false"))
    return tasks


def build_circuit_suite(per_cell: int = 20, depths: tuple[int, ...] = (2, 4, 8)) -> list[CircuitTask]:
    suite: list[CircuitTask] = []
    for d in depths:
        suite.extend(generate_carry_mod_tasks(per_cell, d))
        suite.extend(generate_s5_word_tasks(per_cell, d))
        suite.extend(generate_prolog_horn_tasks(per_cell, d))
    return suite


def main() -> None:
    parser = argparse.ArgumentParser(description="Circuit-complexity depth benchmark generator/evaluator.")
    parser.add_argument("--self-test", action="store_true", help="Verify generators and print sample tasks.")
    parser.add_argument("--per-cell", type=int, default=20)
    parser.add_argument("--out-jsonl", type=str, default="")
    args = parser.parse_args()

    suite = build_circuit_suite(per_cell=args.per_cell)
    if args.out_jsonl:
        with open(args.out_jsonl, "w", encoding="utf-8") as f:
            for t in suite:
                f.write(json.dumps(t.__dict__, ensure_ascii=False) + "\n")
        print(f"Wrote {len(suite)} circuit tasks to {args.out_jsonl}")

    if args.self_test or not args.out_jsonl:
        by_fam: dict[str, int] = {}
        for t in suite:
            by_fam[t.family] = by_fam.get(t.family, 0) + 1
        print(f"Generated {len(suite)} tasks: {by_fam}")
        for fam in ("carry_mod_chain", "s5_word_problem", "prolog_horn_chain"):
            ex = next(t for t in suite if t.family == fam and t.depth == 4)
            print(f"\n--- Sample [{fam}, depth=4] ---")
            print(ex.prompt)
            print(f"Answer: {ex.answer}")


if __name__ == "__main__":
    main()
