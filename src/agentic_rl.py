"""Phase 4B zero-idle asynchronous agentic RL primitives.

Provides:
  1. Protocol & OS Harness Randomization (`HarnessSpec`, `ProtocolOSShim`) across
     JSON / XML / Fenced-Directive tool schemas and Linux POSIX vs. Windows PowerShell
     (`C:\\Users\\Agent\\workspace`) virtualized paths and error surfaces.
  2. Parametric Symbolic Problem Mutation (`ParametricVariantGenerator`) producing
     seed-unique mathematical and algorithmic variants with exact reference answers.
  3. Sub-millisecond Offline Knowledge Search (`OfflineKnowledgeSearch`) backed by
     read-only SQLite FTS5 (`bm25()`), containing theorems and API docs without leaked answers.
  4. Pre-warmed Memory Micro-Sandbox Pool (`AsyncMicroSandboxPool`) using `forkserver`
     and `/dev/shm` tmpfs workspaces for non-blocking Python verification.
  5. Non-negative RLOO Search-Toll Scorer (`score_agentic_episode`) eliminating both
     lazy abstention and blind guessing reward hacking.
"""

from __future__ import annotations

from concurrent.futures import Future, ProcessPoolExecutor, ThreadPoolExecutor
from dataclasses import dataclass
import json
import math
import multiprocessing as mp
import os
from pathlib import Path
import random
import re
import socket
import sqlite3
import subprocess
import sys
import tempfile
from typing import Any

from src.rlvr_verifiers import (
    extract_code_block,
    has_explicit_cot_leak,
    verify_math_answer,
)

DEFAULT_KNOWLEDGE_DB = Path(
    "/data/turing-language-lab/omni-modal/prepared-v3/phase-4b-knowledge/knowledge_fts5.sqlite"
)

TOOL_PROTOCOLS = ("json_function", "xml_tag", "fenced_directive")
OS_PERSONAS = ("linux_posix", "windows_powershell")
CANONICAL_ACTIONS = ("run_python", "search_docs", "submit_answer")

_WINDOWS_WORKSPACE = r"C:\Users\Agent\workspace"
_LINUX_WORKSPACE = "/workspace"

_UNADAPTED_POSIX_CMD_RE = re.compile(
    r"(?:^|[;&|]\s*)(ls\s+-[a-zA-Z]+|rm\s+-rf\b|cat\s+/|grep\s+-[a-zA-Z]*r|chmod\s+\+x|export\s+[A-Z_]+=)",
    re.MULTILINE,
)


@dataclass(frozen=True)
class HarnessSpec:
    protocol: str
    os_persona: str
    run_tool_name: str
    search_tool_name: str
    submit_tool_name: str

    @property
    def workspace_root(self) -> str:
        return _WINDOWS_WORKSPACE if self.os_persona == "windows_powershell" else _LINUX_WORKSPACE


@dataclass(frozen=True)
class ParsedAgentAction:
    kind: str  # "run_python" | "search_docs" | "submit_answer" | "invalid"
    payload: str
    raw_tool_name: str = ""
    error: str = ""


def sample_harness_spec(rng: random.Random) -> HarnessSpec:
    """Sample a randomized tool-calling protocol and operating-system persona."""
    protocol = rng.choice(TOOL_PROTOCOLS)
    os_persona = rng.choice(OS_PERSONAS)
    run_aliases = ("run_python", "exec_py", "python_sandbox")
    search_aliases = ("search_docs", "lookup_reference", "kb_search")
    submit_aliases = ("submit_answer", "final_submit", "finish_task")
    return HarnessSpec(
        protocol=protocol,
        os_persona=os_persona,
        run_tool_name=rng.choice(run_aliases),
        search_tool_name=rng.choice(search_aliases),
        submit_tool_name=rng.choice(submit_aliases),
    )


def render_harness_system_prompt(spec: HarnessSpec) -> str:
    """Render the dynamic scaffolding contract for the sampled protocol and OS."""
    if spec.os_persona == "windows_powershell":
        os_header = (
            f"Environment: Windows 11 x64 (PowerShell 7). Working directory: `{spec.workspace_root}`.\n"
            "Use Windows path conventions (`C:\\Users\\Agent\\workspace\\...` or `pathlib.Path`). "
            "POSIX-only shell flags (`ls -la`, `rm -rf`, `/tmp/...`) are unavailable."
        )
    else:
        os_header = (
            f"Environment: Linux x86_64 (POSIX). Working directory: `{spec.workspace_root}`.\n"
            "Standard relative or `/workspace/...` paths are supported."
        )

    if spec.protocol == "json_function":
        fmt_doc = (
            "Emit exactly one JSON object per turn:\n"
            f'- Execute Python code: `{{"tool": "{spec.run_tool_name}", "code": "<python code>"}}`\n'
            f'- Search reference theorems/docs: `{{"tool": "{spec.search_tool_name}", "query": "<keywords>"}}`\n'
            f'- Submit final answer (ONCE only): `{{"tool": "{spec.submit_tool_name}", "answer": "<final value>"}}`'
        )
    elif spec.protocol == "xml_tag":
        fmt_doc = (
            "Emit exactly one XML tool block per turn:\n"
            f'- Execute Python code: `<tool_call name="{spec.run_tool_name}">...code...</tool_call>`\n'
            f'- Search reference theorems/docs: `<tool_call name="{spec.search_tool_name}">...query...</tool_call>`\n'
            f'- Submit final answer (ONCE only): `<tool_call name="{spec.submit_tool_name}">...final value...</tool_call>`'
        )
    elif spec.protocol == "fenced_directive":
        fmt_doc = (
            "Emit exactly one fenced directive block per turn:\n"
            f"- Execute Python code:\n  ```{spec.run_tool_name}\n  ...code...\n  ```\n"
            f"- Search reference theorems/docs:\n  ```{spec.search_tool_name}\n  ...query...\n  ```\n"
            f"- Submit final answer (ONCE only):\n  ```{spec.submit_tool_name}\n  ...final value...\n  ```"
        )
    else:
        raise ValueError(f"unknown harness protocol: {spec.protocol!r}")

    return f"{os_header}\n\n{fmt_doc}"


def parse_harness_action(response: str, spec: HarnessSpec) -> ParsedAgentAction:
    """Parse an assistant turn strictly according to the active `HarnessSpec`."""
    alias_map = {
        spec.run_tool_name: "run_python",
        spec.search_tool_name: "search_docs",
        spec.submit_tool_name: "submit_answer",
    }
    text = response.strip()
    if not text:
        return ParsedAgentAction("invalid", "", error="Empty action output.")

    if spec.protocol == "json_function":
        candidate = text
        fence = re.search(r"```(?:json)?\s*\n(.*?)```", text, re.DOTALL | re.IGNORECASE)
        if fence:
            candidate = fence.group(1).strip()
        else:
            brace_start = text.find("{")
            brace_end = text.rfind("}")
            if 0 <= brace_start < brace_end:
                candidate = text[brace_start : brace_end + 1]
        try:
            obj = json.loads(candidate)
        except json.JSONDecodeError as exc:
            return ParsedAgentAction("invalid", "", error=f"Malformed JSON tool call: {exc.msg}")
        if not isinstance(obj, dict):
            return ParsedAgentAction("invalid", "", error="JSON tool call must be an object.")
        tname = str(obj.get("tool") or "")
        canonical = alias_map.get(tname)
        if canonical is None:
            return ParsedAgentAction(
                "invalid", "", raw_tool_name=tname, error=f"Unknown tool {tname!r} in current harness."
            )
        field = {"run_python": "code", "search_docs": "query", "submit_answer": "answer"}[canonical]
        payload = str(obj.get(field) if field in obj else obj.get("input", "")).strip()
        return ParsedAgentAction(canonical, payload, raw_tool_name=tname)

    if spec.protocol == "xml_tag":
        m = re.search(
            r'<tool_call\s+name=["\']([^"\']+)["\']\s*>(.*?)</tool_call>',
            text,
            re.DOTALL | re.IGNORECASE,
        )
        if not m:
            return ParsedAgentAction(
                "invalid", "", error="Expected `<tool_call name=\"...\">...</tool_call>` block."
            )
        tname = m.group(1).strip()
        canonical = alias_map.get(tname)
        if canonical is None:
            return ParsedAgentAction(
                "invalid", "", raw_tool_name=tname, error=f"Unknown XML tool {tname!r}."
            )
        return ParsedAgentAction(canonical, m.group(2).strip(), raw_tool_name=tname)

    if spec.protocol == "fenced_directive":
        m = re.search(r"```([A-Za-z0-9_-]+)\s*\n(.*?)```", text, re.DOTALL)
        if not m:
            return ParsedAgentAction("invalid", "", error="Expected fenced directive block.")
        tname = m.group(1).strip()
        canonical = alias_map.get(tname)
        if canonical is None:
            return ParsedAgentAction(
                "invalid", "", raw_tool_name=tname, error=f"Unrecognized directive fence `{tname}`."
            )
        return ParsedAgentAction(canonical, m.group(2).strip(), raw_tool_name=tname)

    raise ValueError(f"unsupported protocol: {spec.protocol!r}")


def virtualize_code_for_os(
    code: str,
    spec: HarnessSpec,
    sandbox_dir: str,
) -> tuple[str | None, str | None]:
    """Map virtualized OS workspace paths to `sandbox_dir` or return realistic OS error."""
    if spec.os_persona == "windows_powershell":
        if "/tmp/" in code or "/workspace/" in code:
            return (
                None,
                "FileNotFoundError: [WinError 3] The system cannot find the path specified: "
                "'/workspace' (Windows environment requires 'C:\\\\Users\\\\Agent\\\\workspace' or relative paths).",
            )
        bad_cmd = _UNADAPTED_POSIX_CMD_RE.search(code)
        if bad_cmd:
            tok = bad_cmd.group(1).split()[0]
            return (
                None,
                f"PowerShell Error: '{tok}' POSIX flag syntax is not supported on Windows PowerShell.",
            )
        escaped_sb = sandbox_dir.replace("\\", "/")
        mapped = code.replace("C:\\\\Users\\\\Agent\\\\workspace", escaped_sb)
        mapped = mapped.replace("C:\\Users\\Agent\\workspace", escaped_sb)
        return mapped, None

    if "C:\\Users\\Agent" in code or "C:\\\\Users\\\\Agent" in code:
        return (
            None,
            "FileNotFoundError: [Errno 2] No such file or directory: 'C:\\\\Users\\\\Agent\\\\workspace' "
            "(POSIX Linux environment uses '/workspace' or relative paths).",
        )
    mapped = code.replace("/workspace", sandbox_dir)
    return mapped, None


def _execute_python_isolated(
    code: str,
    spec: HarnessSpec,
    timeout_seconds: float = 2.0,
    python_bin: str | None = None,
) -> str:
    """Worker target executing isolated Python inside `/dev/shm` (fallback `/tmp`)."""
    shm_root = "/dev/shm" if os.path.isdir("/dev/shm") and os.access("/dev/shm", os.W_OK) else None
    exe = python_bin or sys.executable
    with tempfile.TemporaryDirectory(dir=shm_root, prefix="tll_sbx_") as tmp:
        mapped_code, os_err = virtualize_code_for_os(code, spec, tmp)
        if os_err is not None:
            return os_err
        assert mapped_code is not None
        script = Path(tmp) / "step.py"
        script.write_text(mapped_code + "\n", encoding="utf-8")
        env = {
            "PATH": os.environ.get("PATH", "/usr/bin:/bin"),
            "PYTHONDONTWRITEBYTECODE": "1",
            "PYTHONNOUSERSITE": "1",
            "CUDA_VISIBLE_DEVICES": "",
            "MPLBACKEND": "Agg",
        }
        try:
            proc = subprocess.run(
                [exe, "-I", "-B", str(script)],
                cwd=tmp,
                env=env,
                capture_output=True,
                text=True,
                timeout=timeout_seconds,
            )
        except subprocess.TimeoutExpired:
            return f"TimeoutError: Execution exceeded {timeout_seconds:.1f}s limit."
        out = (proc.stdout or "") + ("\n" + proc.stderr if proc.stderr else "")
        out = out.strip()
        if spec.os_persona == "windows_powershell":
            out = out.replace(tmp, _WINDOWS_WORKSPACE)
        else:
            out = out.replace(tmp, _LINUX_WORKSPACE)
        if len(out) > 2048:
            out = out[:2048] + "\n...[truncated]"
        return out if out else f"[exit_code={proc.returncode}, no stdout]"


def _verify_python_submission_isolated(
    candidate_payload: str,
    test_code: str,
    timeout_seconds: float = 2.5,
    python_bin: str | None = None,
) -> bool:
    """Execute submitted Python code against hidden `test_code` inside `/dev/shm`."""
    solution = extract_code_block(candidate_payload)
    if not solution or not test_code.strip():
        return False
    shm_root = "/dev/shm" if os.path.isdir("/dev/shm") and os.access("/dev/shm", os.W_OK) else None
    exe = python_bin or sys.executable
    with tempfile.TemporaryDirectory(dir=shm_root, prefix="tll_vrf_") as tmp:
        script = Path(tmp) / "verify_submit.py"
        script.write_text(f"{solution}\n\n{test_code}\n", encoding="utf-8")
        env = {
            "PATH": os.environ.get("PATH", "/usr/bin:/bin"),
            "PYTHONDONTWRITEBYTECODE": "1",
            "PYTHONNOUSERSITE": "1",
            "CUDA_VISIBLE_DEVICES": "",
            "MPLBACKEND": "Agg",
        }
        try:
            proc = subprocess.run(
                [exe, "-I", "-B", str(script)],
                cwd=tmp,
                env=env,
                capture_output=True,
                text=True,
                timeout=timeout_seconds,
            )
        except (subprocess.TimeoutExpired, OSError):
            return False
        return proc.returncode == 0


def _forkserver_unix_socket_available() -> bool:
    """Check whether AF_UNIX socket bind is permitted in the current container."""
    af_unix = getattr(socket, "AF_UNIX", None)
    if af_unix is None:
        return False
    probe_dir = tempfile.mkdtemp(prefix="tll_sock_")
    sock_path = os.path.join(probe_dir, "probe.sock")
    try:
        with socket.socket(af_unix, socket.SOCK_STREAM) as s:
            s.bind(sock_path)
        return True
    except OSError:
        return False
    finally:
        try:
            if os.path.exists(sock_path):
                os.unlink(sock_path)
            os.rmdir(probe_dir)
        except OSError:
            pass


class AsyncMicroSandboxPool:
    """Non-blocking `forkserver` micro-sandbox pool eliminating GPU rollout stalls."""

    def __init__(self, max_workers: int = 8, python_bin: str | None = None) -> None:
        self._python_bin = python_bin or sys.executable
        if _forkserver_unix_socket_available():
            ctx = mp.get_context("forkserver")
            self._pool: ProcessPoolExecutor | ThreadPoolExecutor = ProcessPoolExecutor(
                max_workers=max_workers,
                mp_context=ctx,
            )
        else:
            self._pool = ThreadPoolExecutor(max_workers=max_workers)

    def submit_python(
        self,
        code: str,
        spec: HarnessSpec,
        *,
        timeout_seconds: float = 2.0,
    ) -> Future[str]:
        return self._pool.submit(
            _execute_python_isolated,
            code,
            spec,
            timeout_seconds,
            self._python_bin,
        )

    def submit_code_verification(
        self,
        candidate_payload: str,
        test_code: str,
        *,
        timeout_seconds: float = 2.5,
    ) -> Future[bool]:
        return self._pool.submit(
            _verify_python_submission_isolated,
            candidate_payload,
            test_code,
            timeout_seconds,
            self._python_bin,
        )

    def close(self) -> None:
        self._pool.shutdown(wait=True)

    def __enter__(self) -> AsyncMicroSandboxPool:
        return self

    def __exit__(self, *_: Any) -> None:
        self.close()


class OfflineKnowledgeSearch:
    """Sub-millisecond read-only SQLite FTS5 BM25 theorem & API documentation retriever."""

    def __init__(self, db_path: Path = DEFAULT_KNOWLEDGE_DB) -> None:
        if not Path(db_path).is_file():
            raise FileNotFoundError(f"offline knowledge FTS5 database not found: {db_path}")
        self.db_path = Path(db_path)
        self._con = sqlite3.connect(f"file:{self.db_path}?mode=ro&immutable=1", uri=True)

    def search(self, query: str, *, top_k: int = 3, max_chars: int = 900) -> list[dict[str, str]]:
        tokens = re.findall(r"[A-Za-z0-9_]{2,}", query.lower())
        if not tokens:
            return []
        fts_query = " OR ".join(f'"{tok}"' for tok in tokens[:10])
        rows = self._con.execute(
            """
            SELECT domain, title, body
            FROM docs_fts
            WHERE docs_fts MATCH ?
            ORDER BY bm25(docs_fts, 1.0, 2.5, 1.0)
            LIMIT ?
            """,
            (fts_query, int(top_k)),
        ).fetchall()
        results: list[dict[str, str]] = []
        for domain, title, body in rows:
            snippet = str(body).strip()
            if len(snippet) > max_chars:
                snippet = snippet[:max_chars].rsplit(" ", 1)[0] + "..."
            results.append({"domain": str(domain), "title": str(title), "snippet": snippet})
        return results

    def close(self) -> None:
        self._con.close()


@dataclass(frozen=True)
class ParametricProblem:
    variant_id: str
    family: str
    difficulty: int  # 1 (easy) .. 3 (hard)
    prompt: str
    gold_answer: str


class ParametricVariantGenerator:
    """GSM-Symbolic style dynamic problem generator preventing answer memorization."""

    FAMILIES = (
        "modular_inverse_crt",
        "vieta_symmetric_poly",
        "stars_and_bars_bounded",
        "matrix_det_trace",
        "arithmetic_geometric_sum",
        "elastic_collision_1d",
        "linear_recurrence_mod",
        "totient_divisor_convolution",
    )

    def generate(
        self,
        seed: int,
        *,
        family: str | None = None,
        difficulty: int = 2,
    ) -> ParametricProblem:
        if difficulty not in (1, 2, 3):
            raise ValueError("difficulty must be 1, 2, or 3")
        rng = random.Random(seed)
        chosen = family or rng.choice(self.FAMILIES)

        if chosen == "modular_inverse_crt":
            primes = [17, 19, 23, 29, 31, 37, 41, 43, 47, 53, 59, 61] if difficulty == 1 else [
                101, 103, 107, 109, 113, 127, 131, 137, 139, 149, 151, 157, 163,
            ]
            p, q = rng.sample(primes, 2)
            a = rng.randint(2, p - 2)
            b = rng.randint(2, q - 2)
            exp = 1 if difficulty == 1 else (2 if difficulty == 2 else 3)
            mod = p * q
            # Find unique x in [0, p*q) with x ≡ a^exp (mod p) and x ≡ b^exp (mod q)
            r_p = pow(a, exp, p)
            r_q = pow(b, exp, q)
            inv_p_q = pow(p, -1, q)
            k = ((r_q - r_p) * inv_p_q) % q
            ans = r_p + p * k
            prompt = (
                f"Find the unique integer $x \\in [0, {mod})$ satisfying the simultaneous congruences:\n"
                f"$$x \\equiv {a}^{{{exp}}} \\pmod{{{p}}}, \\qquad x \\equiv {b}^{{{exp}}} \\pmod{{{q}}}.$$"
            )
            return ParametricProblem(f"crt:{seed}", chosen, difficulty, prompt, str(ans))

        if chosen == "vieta_symmetric_poly":
            s1 = rng.randint(3, 9 + 4 * difficulty) * rng.choice((-1, 1))
            s2 = rng.randint(-12 * difficulty, 12 * difficulty)
            s3 = rng.randint(2, 8 + 5 * difficulty) * rng.choice((-1, 1))
            # r1 + r2 + r3 = s1, r1*r2 + r2*r3 + r3*r1 = s2, r1*r2*r3 = s3
            # r1^3 + r2^3 + r3^3 = s1^3 - 3*s1*s2 + 3*s3
            power_sum_2 = s1 * s1 - 2 * s2
            power_sum_3 = s1**3 - 3 * s1 * s2 + 3 * s3
            ans = power_sum_2 if difficulty == 1 else power_sum_3
            exp_target = 2 if difficulty == 1 else 3
            c2 = -s1
            c1 = s2
            c0 = -s3
            prompt = (
                f"Let $r_1, r_2, r_3$ be the complex roots of the cubic polynomial "
                f"$P(z) = z^3 + ({c2})z^2 + ({c1})z + ({c0})$. "
                f"Compute the exact value of $r_1^{exp_target} + r_2^{exp_target} + r_3^{exp_target}$."
            )
            return ParametricProblem(f"vieta:{seed}", chosen, difficulty, prompt, str(ans))

        if chosen == "stars_and_bars_bounded":
            k_vars = 3 if difficulty == 1 else (4 if difficulty == 2 else 5)
            lower = rng.randint(1, 3)
            extra = rng.randint(6, 10 + 6 * difficulty)
            upper = lower + rng.randint(4, 5 + 2 * difficulty)
            total = k_vars * lower + extra
            # Count integer tuples (x_1..x_k) with lower <= x_i <= upper and sum = total
            # Shift y_i = x_i - lower -> 0 <= y_i <= cap, sum = extra via inclusion-exclusion
            cap = upper - lower
            ans = 0
            for j in range(k_vars + 1):
                rem = extra - j * (cap + 1)
                if rem < 0:
                    break
                term = math.comb(k_vars, j) * math.comb(rem + k_vars - 1, k_vars - 1)
                ans += -term if (j % 2 == 1) else term
            prompt = (
                f"How many ordered {k_vars}-tuples of integers $(x_1, \\dots, x_{{{k_vars}}})$ satisfy "
                f"${lower} \\le x_i \\le {upper}$ for every $1 \\le i \\le {k_vars}$ and "
                f"$x_1 + \\dots + x_{{{k_vars}}} = {total}$?"
            )
            return ParametricProblem(f"comb:{seed}", chosen, difficulty, prompt, str(ans))

        if chosen == "matrix_det_trace":
            a11, a12, a13 = [rng.randint(-5 * difficulty, 5 * difficulty) for _ in range(3)]
            a21, a22, a23 = [rng.randint(-5 * difficulty, 5 * difficulty) for _ in range(3)]
            a31, a32, a33 = [rng.randint(-5 * difficulty, 5 * difficulty) for _ in range(3)]
            det = (
                a11 * (a22 * a33 - a23 * a32)
                - a12 * (a21 * a33 - a23 * a31)
                + a13 * (a21 * a32 - a22 * a31)
            )
            tr = a11 + a22 + a33
            ans = det if difficulty == 1 else det + tr * tr
            expr_desc = "\\det(M)" if difficulty == 1 else "\\det(M) + (\\operatorname{tr}(M))^2"
            prompt = (
                f"Given the $3 \\times 3$ integer matrix\n"
                f"$$M = \\begin{{pmatrix}} {a11} & {a12} & {a13} \\\\ {a21} & {a22} & {a23} \\\\ {a31} & {a32} & {a33} \\end{{pmatrix}},$$\n"
                f"compute the exact integer value of ${expr_desc}$."
            )
            return ParametricProblem(f"mat:{seed}", chosen, difficulty, prompt, str(ans))

        if chosen == "arithmetic_geometric_sum":
            n_terms = rng.randint(5, 6 + 2 * difficulty)
            a0 = rng.randint(2, 9)
            d = rng.randint(2, 7)
            r = 2 if difficulty == 1 else 3
            ans = sum((a0 + k * d) * (r**k) for k in range(n_terms))
            prompt = (
                f"Evaluate the exact finite arithmetic-geometric sum:\n"
                f"$$S = \\sum_{{k=0}}^{{{n_terms - 1}}} ({a0} + {d}k) \\cdot {r}^k.$$"
            )
            return ParametricProblem(f"agsum:{seed}", chosen, difficulty, prompt, str(ans))

        if chosen == "elastic_collision_1d":
            # Choose m1, m2 so (m1 + m2) divides 2*m1 and 2*m2 cleanly or gives exact integer velocity
            scale = rng.randint(1, 3 * difficulty)
            u_ratio = rng.choice([(1, 3), (1, 1), (3, 5), (2, 6)])
            m1 = u_ratio[0] * scale
            m2 = u_ratio[1] * scale
            step = (m1 + m2) // math.gcd(2 * m1, m1 + m2)
            v1 = rng.randint(4, 12) * step
            v2 = -rng.randint(1, 8) * step
            # 1D perfectly elastic collision: v1_final = ((m1 - m2)*v1 + 2*m2*v2) / (m1 + m2)
            v2_final = ((m2 - m1) * v2 + 2 * m1 * v1) // (m1 + m2)
            prompt = (
                f"Along a frictionless 1D track, particle A of mass $m_1 = {m1}\\text{{ kg}}$ moving at "
                f"$v_1 = {v1}\\text{{ m/s}}$ undergoes a head-on perfectly elastic collision with particle B "
                f"of mass $m_2 = {m2}\\text{{ kg}}$ moving at $v_2 = {v2}\\text{{ m/s}}$. "
                f"What is the final velocity (in $\\text{{m/s}}$, with sign) of particle B after the collision?"
            )
            return ParametricProblem(f"phys:{seed}", chosen, difficulty, prompt, str(v2_final))

        if chosen == "linear_recurrence_mod":
            mod = 1_000_000_007
            c1 = rng.randint(2, 7)
            c2 = rng.randint(1, 6)
            c3 = rng.randint(1, 5)
            a0, a1, a2 = rng.randint(1, 5), rng.randint(2, 8), rng.randint(3, 11)
            n_idx = rng.randint(18, 35) if difficulty == 1 else (
                rng.randint(80, 200) if difficulty == 2 else rng.randint(250, 600)
            )
            seq = [a0, a1, a2]
            for _ in range(3, n_idx + 1):
                seq.append((c1 * seq[-1] + c2 * seq[-2] + c3 * seq[-3]) % mod)
            ans = seq[n_idx]
            prompt = (
                f"A sequence $(a_n)_{{n \\ge 0}}$ satisfies $a_0 = {a0}$, $a_1 = {a1}$, $a_2 = {a2}$, and\n"
                f"$$a_n = {c1}a_{{n-1}} + {c2}a_{{n-2}} + {c3}a_{{n-3}} \\quad (n \\ge 3).$$\n"
                f"Compute $a_{{{n_idx}}} \\bmod {mod}$."
            )
            return ParametricProblem(f"linrec:{seed}", chosen, difficulty, prompt, str(ans))

        if chosen == "totient_divisor_convolution":
            primes = [3, 5, 7, 11, 13, 17, 19, 23]
            chosen_p = rng.sample(primes, 2 if difficulty == 1 else 3)
            exps = [rng.randint(1, 1 + difficulty) for _ in chosen_p]
            n_val = 1
            # sum_{d | n} d * phi(n / d) is multiplicative; on p^k it equals p^k + k * p^(k-1) * (p - 1)?
            # Wait: for p^k, divisors d = p^j (0 <= j <= k):
            # j < k: d * phi(p^(k-j)) = p^j * p^(k-j-1)*(p-1) = p^(k-1)*(p-1) (there are k such terms)
            # j = k: p^k * phi(1) = p^k. Total = p^k + k * p^(k-1) * (p - 1).
            ans = 1
            for p_val, k_exp in zip(chosen_p, exps):
                n_val *= p_val**k_exp
                ans *= (p_val**k_exp) + k_exp * (p_val ** (k_exp - 1)) * (p_val - 1)
            prompt = (
                f"Let $\\varphi$ denote Euler's totient function. Evaluate the Pillai arithmetic sum\n"
                f"$$P({n_val}) = \\sum_{{d \\mid {n_val}}} d \\cdot \\varphi\\!\\left(\\frac{{{n_val}}}{{d}}\\right)$$\n"
                f"(equivalently $\\sum_{{k=1}}^{{{n_val}}} \\gcd(k, {n_val})$)."
            )
            return ParametricProblem(f"pillai:{seed}", chosen, difficulty, prompt, str(ans))

        raise ValueError(f"unknown parametric family: {chosen!r}")


def score_agentic_episode(
    *,
    submitted_answers: list[str],
    gold_answer: str = "",
    num_searches: int,
    assistant_turns: list[str],
    verifier: str = "math",
    test_code: str = "",
    code_passed: bool | None = None,
    sandbox_timeout: float = 2.5,
    search_toll: float = 0.02,
    min_correct_reward: float = 0.70,
) -> float:
    """Non-negative RLOO Search-Toll reward preventing lazy abstention and blind guessing.

    - Lazy no-submit (`len(submitted_answers) == 0`) -> `0.0`
    - Brute-force multi-submit (`len(submitted_answers) > 1`) -> `0.0`
    - Any explicit `<think>`/`<reasoning>` leak in any assistant turn -> `0.0`
    - Wrong answer (`verify_math_answer == 0.0` or failed unit tests) -> `0.0`
    - Verified unique correct submission -> `max(min_correct_reward, 1.0 - search_toll * num_searches)`
    """
    if len(submitted_answers) != 1:
        return 0.0
    if any(has_explicit_cot_leak(turn) for turn in assistant_turns):
        return 0.0
    if num_searches < 0:
        raise ValueError("num_searches must be non-negative")
    raw_sub = submitted_answers[0].strip()
    if not raw_sub:
        return 0.0
    if verifier == "code_test":
        passed = (
            bool(code_passed)
            if code_passed is not None
            else _verify_python_submission_isolated(
                raw_sub,
                test_code,
                timeout_seconds=sandbox_timeout,
            )
        )
        if not passed:
            return 0.0
        return float(max(min_correct_reward, 1.0 - search_toll * float(num_searches)))

    gold_clean = gold_answer.strip()
    if re.fullmatch(r"[-+]?\d+", gold_clean) and re.fullmatch(r"[-+]?\d+", raw_sub):
        if int(raw_sub) != int(gold_clean):
            return 0.0
        return float(max(min_correct_reward, 1.0 - search_toll * float(num_searches)))
    boxed_wrapped = raw_sub if "\\boxed" in raw_sub else f"\\boxed{{{raw_sub}}}"
    if verify_math_answer(boxed_wrapped, gold_clean) < 1.0:
        return 0.0
    return float(max(min_correct_reward, 1.0 - search_toll * float(num_searches)))


def update_curriculum_difficulty(
    current_difficulty: int,
    group_rewards: list[float],
) -> tuple[int, bool]:
    """Adjust parametric difficulty to stay at the competence edge (`0 < mean_R < 1`).

    Returns `(next_difficulty, should_train_on_group)`.
    """
    if not group_rewards:
        raise ValueError("group_rewards must be non-empty")
    all_solved = all(r >= 0.70 for r in group_rewards)
    all_failed = all(r == 0.0 for r in group_rewards)
    spread = max(group_rewards) - min(group_rewards)
    if all_solved:
        return min(3, current_difficulty + 1), False
    if all_failed:
        return max(1, current_difficulty - 1), False
    return current_difficulty, spread > 1e-7
