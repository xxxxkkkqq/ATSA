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

from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass
import json
import math
from pathlib import Path
import random
import re
import sqlite3
import subprocess
import sys
import tempfile
from typing import Any

from src import runtime_config as runtime
from src.rlvr_verifiers import (
    extract_code_block,
    has_explicit_cot_leak,
    verify_math_answer,
)

DEFAULT_KNOWLEDGE_DB = runtime.KNOWLEDGE_DB

TOOL_PROTOCOLS = ("json_function", "xml_tag", "fenced_directive")
OS_PERSONAS = ("linux_posix", "windows_powershell")
CANONICAL_ACTIONS = ("run_python", "search_docs", "submit_answer")

_WINDOWS_WORKSPACE = r"C:\Users\Agent\workspace"
_WINDOWS_WORKSPACE_ESCAPED = _WINDOWS_WORKSPACE.replace("\\", "\\\\")
_WINDOWS_WORKSPACE_SLASH = _WINDOWS_WORKSPACE.replace("\\", "/")
_WIN_WS_USER_PAT = "(?:" + re.escape(_WINDOWS_WORKSPACE.split("\\")[2]) + "|Agent)"
_WIN_WS_ESCAPED_RE = re.compile(
    rf"[cC]:\\\\Users\\\\{_WIN_WS_USER_PAT}\\\\workspace((?:\\\\[^'\"\\\r\n]*)*)(?=['\"\s)\]}}]|\\[^\\]|$)"
)
_WIN_WS_RAW_RE = re.compile(
    rf"[cC]:\\Users\\{_WIN_WS_USER_PAT}\\workspace((?:\\[^'\"\\\r\n]*)*)(?=['\"\s)\]}}]|$)"
)
_WIN_WS_SLASH_RE = re.compile(
    rf"[cC]:/Users/{_WIN_WS_USER_PAT}/workspace(?=/|['\"\s)\]}}]|$)"
)
_LINUX_WORKSPACE = "/workspace"
_LINUX_WORKSPACE_PATH_RE = re.compile(r"(?<![a-zA-Z0-9_./\\])/workspace(?=/|['\"\s)\]}]|$)")
_WINDOWS_USERS_RE = re.compile(r"[cC]:(?:\\\\|\\|/)Users(?:\\\\|\\|/)")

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


def sample_harness_spec(
    rng: random.Random,
    *,
    step: int | None = None,
    max_updates: int | None = None,
    curriculum: str = "uniform",
) -> HarnessSpec:
    """Sample a tool-calling protocol and OS persona, optionally following a 3-stage staircase."""
    run_aliases = ("run_python", "exec_py", "python_sandbox", "code_interpreter")
    search_aliases = ("web_search", "search_web", "search_docs", "lookup_reference")
    submit_aliases = ("submit_answer", "final_submit", "finish_task")
    if curriculum == "staircase" and step is not None and max_updates is not None:
        progress = min(max(step / float(max(max_updates, 1)), 0.0), 1.0)
        if progress < 0.30:
            # Stage 1: all 3 protocols with canonical tool names & Linux POSIX so none are forgotten
            protocol = rng.choices(
                ("xml_tag", "json_function", "fenced_directive"),
                weights=(0.50, 0.30, 0.20),
                k=1,
            )[0]
            return HarnessSpec(
                protocol=protocol,
                os_persona="linux_posix",
                run_tool_name="run_python",
                search_tool_name="search_docs",
                submit_tool_name="submit_answer",
            )
        if progress < 0.70:
            # Stage 2: all 3 protocols + dual OS personas, canonical tool names
            return HarnessSpec(
                protocol=rng.choice(TOOL_PROTOCOLS),
                os_persona=rng.choice(OS_PERSONAS),
                run_tool_name="run_python",
                search_tool_name="search_docs",
                submit_tool_name="submit_answer",
            )
    return HarnessSpec(
        protocol=rng.choice(TOOL_PROTOCOLS),
        os_persona=rng.choice(OS_PERSONAS),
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
            "Emit ONLY one JSON tool call per turn (no prose outside the JSON object):\n"
            f'- Execute Python code: `{{"tool": "{spec.run_tool_name}", "code": "<python code>"}}`\n'
            f'- Search web / documentation: `{{"tool": "{spec.search_tool_name}", "query": "<search query>"}}`\n'
            f'- Submit final answer (ONCE only): `{{"tool": "{spec.submit_tool_name}", "answer": "<final value>"}}`'
        )
    elif spec.protocol == "xml_tag":
        fmt_doc = (
            "Emit ONLY one `<tool_call>` block per turn using these exact tool names:\n"
            f'- Execute Python code: `<tool_call>{{"name": "{spec.run_tool_name}", "arguments": {{"code": "<python code>"}}}}</tool_call>`\n'
            f'- Search web / documentation: `<tool_call>{{"name": "{spec.search_tool_name}", "arguments": {{"query": "<search query>"}}}}</tool_call>`\n'
            f'- Submit final answer (ONCE only): `<tool_call>{{"name": "{spec.submit_tool_name}", "arguments": {{"answer": "<final value>"}}}}</tool_call>`'
        )
    elif spec.protocol == "fenced_directive":
        fmt_doc = (
            "Emit ONLY one fenced directive block per turn (do not use JSON or XML tool calls):\n"
            f"- Execute Python code:\n```{spec.run_tool_name}\nprint(1 + 1)\n```\n"
            f"- Search web / documentation:\n```{spec.search_tool_name}\nsearch query\n```\n"
            f"- Submit final answer (ONCE only):\n```{spec.submit_tool_name}\nfinal value\n```"
        )
    else:
        raise ValueError(f"unknown harness protocol: {spec.protocol!r}")

    return f"{os_header}\n\n{fmt_doc}"


def format_harness_action(kind: str, payload: str, spec: HarnessSpec) -> str:
    """Format a canonical agent action strictly according to `spec`."""
    tool_map = {
        "run_python": (spec.run_tool_name, "code"),
        "search_docs": (spec.search_tool_name, "query"),
        "submit_answer": (spec.submit_tool_name, "answer"),
    }
    if kind not in tool_map:
        raise ValueError(f"unknown canonical action kind: {kind!r}")
    tool_name, field = tool_map[kind]
    if spec.protocol == "json_function":
        return json.dumps({"tool": tool_name, field: payload}, ensure_ascii=False)
    if spec.protocol == "xml_tag":
        obj = {"name": tool_name, "arguments": {field: payload}}
        return f"<tool_call>{json.dumps(obj, ensure_ascii=False)}</tool_call>"
    if spec.protocol == "fenced_directive":
        return f"```{tool_name}\n{payload}\n```"
    raise ValueError(f"unsupported protocol: {spec.protocol!r}")


def _parse_json_tool_payload(
    obj: dict[str, Any],
    alias_map: dict[str, str],
    spec: HarnessSpec,
) -> ParsedAgentAction:
    fn_sub = obj.get("function") if isinstance(obj.get("function"), dict) else None
    tname = str(
        obj.get("tool")
        or obj.get("name")
        or (fn_sub.get("name") if fn_sub else "")
        or ""
    ).strip()
    canonical = alias_map.get(tname)
    if canonical is None:
        return ParsedAgentAction(
            "invalid",
            "",
            raw_tool_name=tname,
            error=(
                f"Unknown tool {tname!r}. You MUST use one of: "
                f"{spec.run_tool_name!r} (code), {spec.search_tool_name!r} (query), "
                f"or {spec.submit_tool_name!r} (final answer)."
            ),
        )
    args_obj: dict[str, Any] = obj
    raw_args = obj.get("arguments") if "arguments" in obj else (fn_sub.get("arguments") if fn_sub else None)
    if isinstance(raw_args, dict):
        args_obj = raw_args
    elif isinstance(raw_args, str):
        try:
            parsed_args = json.loads(raw_args, strict=False)
            if isinstance(parsed_args, dict):
                args_obj = parsed_args
        except json.JSONDecodeError:
            pass
    field = {
        "run_python": "code",
        "search_docs": "query",
        "submit_answer": "answer",
    }[canonical]
    alt_fields = {
        "run_python": ("code", "script", "python", "command", "input"),
        "search_docs": ("query", "q", "keywords", "input"),
        "submit_answer": ("answer", "final_answer", "value", "solution", "code", "input"),
    }[canonical]
    val: Any = None
    if field in args_obj:
        val = args_obj[field]
    elif field in obj:
        val = obj[field]
    else:
        for k in alt_fields:
            if k in args_obj:
                val = args_obj[k]
                break
            if k in obj:
                val = obj[k]
                break
    payload = str(val if val is not None else "").strip()
    return ParsedAgentAction(canonical, payload, raw_tool_name=tname)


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
        # The same scanner handles plain, fenced and ChatML-wrapped JSON.
        decoder = json.JSONDecoder(strict=False)
        first_invalid: ParsedAgentAction | None = None
        pos = 0
        while (brace := text.find("{", pos)) >= 0:
            try:
                obj, end = decoder.raw_decode(text, brace)
            except json.JSONDecodeError as exc:
                # A valid inner object is not a complete streamed function call.
                if exc.pos == len(text) or exc.msg.startswith("Unterminated string"):
                    break
                pos = brace + 1
                continue
            pos = end
            parsed_json = _parse_json_tool_payload(obj, alias_map, spec)
            if parsed_json.kind != "invalid":
                return parsed_json
            if first_invalid is None:
                first_invalid = parsed_json
        if first_invalid is not None:
            return first_invalid
        return ParsedAgentAction(
            "invalid",
            "",
            error=(
                "Malformed JSON tool call. Emit one JSON object like "
                f'`{{"tool": "{spec.run_tool_name}", "code": "..."}}` or '
                f'`{{"tool": "{spec.submit_tool_name}", "answer": "<final value>"}}`.'
            ),
        )

    if spec.protocol == "xml_tag":
        m = re.search(
            r'<tool_call\s+name=["\']([^"\']+)["\']\s*>(.*?)</tool_call>',
            text,
            re.DOTALL | re.IGNORECASE,
        )
        if m:
            tname = m.group(1).strip()
            canonical = alias_map.get(tname)
            if canonical is None:
                return ParsedAgentAction(
                    "invalid",
                    "",
                    raw_tool_name=tname,
                    error=(
                        f"Unknown XML tool {tname!r}. Active tools: "
                        f"{spec.run_tool_name!r}, {spec.search_tool_name!r}, {spec.submit_tool_name!r}."
                    ),
                )
            return ParsedAgentAction(canonical, m.group(2).strip(), raw_tool_name=tname)

        decoder = json.JSONDecoder(strict=False)
        for tc_open in re.finditer(r"<tool_call>\s*(?=\{)", text, re.IGNORECASE):
            try:
                obj, end = decoder.raw_decode(text, tc_open.end())
            except json.JSONDecodeError:
                continue
            if isinstance(obj, dict) and re.match(r"\s*</tool_call>", text[end:], re.IGNORECASE):
                return _parse_json_tool_payload(obj, alias_map, spec)

        for t_alias, canonical in alias_map.items():
            m_tag = re.search(
                rf"<{re.escape(t_alias)}>(.*?)</{re.escape(t_alias)}>",
                text,
                re.DOTALL | re.IGNORECASE,
            )
            if m_tag:
                return ParsedAgentAction(canonical, m_tag.group(1).strip(), raw_tool_name=t_alias)

        return ParsedAgentAction(
            "invalid",
            "",
            error=(
                "Expected `<tool_call>` block using active tool names: "
                f'`<tool_call>{{"name": "{spec.run_tool_name}", "arguments": {{"code": "..."}}}}</tool_call>` '
                f'or `<tool_call>{{"name": "{spec.submit_tool_name}", "arguments": {{"answer": "..."}}}}</tool_call>`.'
            ),
        )

    if spec.protocol == "fenced_directive":
        # Backticks inside a quoted argument do not end the directive.
        first_name = ""
        for m in re.finditer(r"```([A-Za-z0-9_-]+)[ \t]*\r?\n(.*?)^[ \t]*```", text, re.DOTALL | re.MULTILINE):
            tname = m.group(1).strip()
            canonical = alias_map.get(tname)
            if canonical is not None:
                return ParsedAgentAction(canonical, m.group(2).strip(), raw_tool_name=tname)
            if not first_name:
                first_name = tname
        if first_name:
            return ParsedAgentAction(
                "invalid",
                "",
                raw_tool_name=first_name,
                error=(
                    f"Unrecognized directive fence `{first_name}`. Start the code fence with "
                    f"```{spec.run_tool_name} , ```{spec.search_tool_name} , or ```{spec.submit_tool_name} ."
                ),
            )
        return ParsedAgentAction(
            "invalid",
            "",
            error=(
                "Expected a fenced directive block: "
                f"```{spec.run_tool_name}\\n...\\n``` or ```{spec.submit_tool_name}\\n<final value>\\n```."
            ),
        )

    raise ValueError(f"unsupported protocol: {spec.protocol!r}")


def virtualize_code_for_os(
    code: str,
    spec: HarnessSpec,
    sandbox_dir: str,
) -> tuple[str | None, str | None]:
    """Map virtualized OS workspace paths to `sandbox_dir` or return realistic OS error."""
    if spec.os_persona == "windows_powershell":
        if "/tmp/" in code or _LINUX_WORKSPACE_PATH_RE.search(code):
            return (
                None,
                "FileNotFoundError: [WinError 3] The system cannot find the path specified: "
                f"'/workspace' (Windows environment requires '{_WINDOWS_WORKSPACE_ESCAPED}' or relative paths).",
            )
        bad_cmd = _UNADAPTED_POSIX_CMD_RE.search(code)
        if bad_cmd:
            tok = bad_cmd.group(1).split()[0]
            return (
                None,
                f"PowerShell Error: '{tok}' POSIX flag syntax is not supported on Windows PowerShell.",
            )
        escaped_sb = sandbox_dir.replace("\\", "/")
        mapped = _WIN_WS_ESCAPED_RE.sub(
            lambda m: escaped_sb + m.group(1).replace("\\\\", "/"),
            code,
        )
        mapped = _WIN_WS_RAW_RE.sub(
            lambda m: escaped_sb + m.group(1).replace("\\", "/"),
            mapped,
        )
        mapped = _WIN_WS_SLASH_RE.sub(lambda _: escaped_sb, mapped)
        return mapped, None

    if _WINDOWS_USERS_RE.search(code):
        return (
            None,
            f"FileNotFoundError: [Errno 2] No such file or directory: '{_WINDOWS_WORKSPACE_ESCAPED}' "
            "(POSIX Linux environment uses '/workspace' or relative paths).",
        )
    mapped = _LINUX_WORKSPACE_PATH_RE.sub(lambda _: sandbox_dir, code)
    return mapped, None


def _execute_python_isolated(
    code: str,
    spec: HarnessSpec,
    timeout_seconds: float = 2.0,
    python_bin: str | None = None,
) -> str:
    """Worker target executing isolated Python inside `bwrap` + tmpfs workspace."""
    from src.rl_v3.sandbox import is_bwrap_available, run_sandboxed_python

    exe = python_bin or sys.executable
    use_bwrap = is_bwrap_available(exe)
    with tempfile.TemporaryDirectory(dir=runtime.SHM_TMP_ROOT, prefix="atsa_sbx_") as tmp:
        target_ws = _LINUX_WORKSPACE if use_bwrap else tmp
        mapped_code, os_err = virtualize_code_for_os(code, spec, target_ws)
        if os_err is not None:
            return os_err
        assert mapped_code is not None
        script = Path(tmp) / "step.py"
        script.write_text(mapped_code + "\n", encoding="utf-8")
        try:
            proc = run_sandboxed_python(
                ["step.py"],
                workspace_dir=Path(tmp),
                python_bin=exe,
                timeout_seconds=timeout_seconds,
            )
        except subprocess.TimeoutExpired:
            return f"TimeoutError: Execution exceeded {timeout_seconds:.1f}s limit."
        except OSError as exc:
            return f"SandboxError: {exc}"
        out = (proc.stdout or "") + ("\n" + proc.stderr if proc.stderr else "")
        out = out.strip()
        if spec.os_persona == "windows_powershell":
            out = out.replace(tmp, _WINDOWS_WORKSPACE).replace(_LINUX_WORKSPACE, _WINDOWS_WORKSPACE)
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
    """Use the same completion-aware isolated grader as single-turn RLVR."""
    from src.rlvr_python_grader import grade_python_solution

    if has_explicit_cot_leak(candidate_payload):
        return False
    return grade_python_solution(
        extract_code_block(candidate_payload), test_code,
        python_bin=python_bin, timeout_seconds=timeout_seconds,
    )


class AsyncMicroSandboxPool:
    """Non-blocking thread-dispatched isolated-subprocess micro-sandbox pool.

    Each sandbox task already runs inside an isolated `subprocess.run` child with
    `/dev/shm` tmpfs cwd and hard timeout, releasing the Python GIL immediately.
    Using `ThreadPoolExecutor` avoids spawning heavyweight `forkserver` worker
    processes that re-import PyTorch (~2s and ~500 MiB RAM per worker).
    """

    def __init__(self, max_workers: int = 8, python_bin: str | None = None) -> None:
        self._python_bin = python_bin or sys.executable
        self._pool: ThreadPoolExecutor = ThreadPoolExecutor(
            max_workers=max(1, int(max_workers)),
            thread_name_prefix="sandbox",
        )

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
            url = _render_synthetic_search_url(str(domain), str(title))
            results.append(
                {"domain": str(domain), "title": str(title), "url": url, "snippet": snippet}
            )
        return results

    def close(self) -> None:
        self._con.close()


def _render_synthetic_search_url(domain: str, title: str) -> str:
    """Render a realistic web/docs URL so offline FTS5 hits match live search-engine SERPs."""
    slug = re.sub(r"[^a-z0-9._-]+", "-", title.strip().lower()).strip("-") or "entry"
    if domain in ("python_api", "python_stdlib"):
        mod = slug.split(".")[0] if "." in slug else slug.split("-")[0]
        return f"https://docs.python.org/3/library/{mod}.html#{slug}"
    if "sympy" in slug:
        return f"https://docs.sympy.org/latest/search.html?q={slug}"
    if "numpy" in slug or "scipy" in slug:
        return f"https://numpy.org/doc/stable/reference/{slug}.html"
    return f"https://proofwiki.org/wiki/{slug}"


def format_search_serp(query: str, hits: list[dict[str, str]]) -> str:
    """Format FTS5 hits as a realistic web SERP (`[1] Title / URL / Snippet`)."""
    if not hits:
        return f'Search results for "{query}":\nNo matching web pages or documentation found.'
    blocks = [f'Search results for "{query}":']
    for idx, h in enumerate(hits, start=1):
        url = h.get("url") or _render_synthetic_search_url(h.get("domain", ""), h.get("title", ""))
        blocks.append(f"[{idx}] {h['title']}\nURL: {url}\nSnippet: {h['snippet']}")
    return "\n\n".join(blocks)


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


def generate_protocol_warmup_episode(
    seed: int,
    spec: HarnessSpec,
    kb: OfflineKnowledgeSearch | None = None,
) -> dict[str, Any]:
    """Build a self-verified multi-turn demonstration teaching `spec`'s tool, error-repair & submit syntax."""
    rng = random.Random(seed)
    mode = seed % 6
    use_search = (seed % 3 == 0)
    retry_turn: tuple[str, str, str] | None = None

    if mode == 0:
        primes = [17, 19, 23, 29, 31, 37, 41, 43, 47, 53]
        p, q = rng.sample(primes, 2)
        a, b = rng.randint(2, p - 2), rng.randint(2, q - 2)
        exp = rng.choice((1, 2))
        r_p, r_q = pow(a, exp, p), pow(b, exp, q)
        ans = str(r_p + p * (((r_q - r_p) * pow(p, -1, q)) % q))
        prompt = (
            f"Find the unique integer $x \\in [0, {p * q})$ satisfying "
            f"$x \\equiv {a}^{{{exp}}} \\pmod{{{p}}}$ and $x \\equiv {b}^{{{exp}}} \\pmod{{{q}}}$."
        )
        py_code = (
            f"p, q = {p}, {q}\n"
            f"rp, rq = pow({a}, {exp}, p), pow({b}, {exp}, q)\n"
            f"x = rp + p * (((rq - rp) * pow(p, -1, q)) % q)\n"
            f"print(x)"
        )
        search_q = "Chinese remainder theorem modular inverse"
        gold, verifier, test_code = ans, "math", ""
    elif mode == 1:
        s1 = rng.randint(3, 11) * rng.choice((-1, 1))
        s2 = rng.randint(-12, 12)
        s3 = rng.randint(2, 9) * rng.choice((-1, 1))
        ans = str(s1**3 - 3 * s1 * s2 + 3 * s3)
        prompt = (
            f"Let $r_1, r_2, r_3$ be the complex roots of "
            f"$P(z) = z^3 + ({-s1})z^2 + ({s2})z + ({-s3})$. "
            f"Compute $r_1^3 + r_2^3 + r_3^3$."
        )
        py_code = f"s1, s2, s3 = {s1}, {s2}, {s3}\nprint(s1**3 - 3*s1*s2 + 3*s3)"
        search_q = "Vieta formulas power sum cubic roots"
        gold, verifier, test_code = ans, "math", ""
    elif mode == 2:
        n_terms = rng.randint(5, 9)
        a0, d, r = rng.randint(2, 9), rng.randint(2, 7), rng.choice((2, 3))
        ans = str(sum((a0 + k * d) * (r**k) for k in range(n_terms)))
        prompt = f"Evaluate $S = \\sum_{{k=0}}^{{{n_terms - 1}}} ({a0} + {d}k) \\cdot {r}^k$."
        py_code = f"print(sum(({a0} + k * {d}) * ({r} ** k) for k in range({n_terms})))"
        search_q = "arithmetic geometric series finite sum"
        gold, verifier, test_code = ans, "math", ""
    elif mode == 3:
        mod = 1_000_000_007
        c1, c2 = rng.randint(2, 6), rng.randint(1, 5)
        a0, a1 = rng.randint(1, 6), rng.randint(2, 9)
        n_idx = rng.randint(15, 35)
        seq = [a0, a1]
        for _ in range(2, n_idx + 1):
            seq.append((c1 * seq[-1] + c2 * seq[-2]) % mod)
        ans = str(seq[n_idx])
        prompt = (
            f"A sequence satisfies $a_0 = {a0}$, $a_1 = {a1}$, and "
            f"$a_n = {c1}a_{{n-1}} + {c2}a_{{n-2}}$ for $n \\ge 2$. "
            f"Compute $a_{{{n_idx}}} \\bmod {mod}$."
        )
        py_code = (
            f"a, b, mod = {a0}, {a1}, {mod}\n"
            f"for _ in range(2, {n_idx + 1}):\n"
            f"    a, b = b, ({c1} * b + {c2} * a) % mod\n"
            f"print(b)"
        )
        search_q = "linear recurrence modulo arithmetic"
        gold, verifier, test_code = ans, "math", ""
    elif mode == 4:
        # Multi-turn error-recovery coding demo: missing offset -> AssertionError -> fixed & verified
        k_div = rng.randint(2, 7)
        offset = rng.randint(1, 5)
        fn_name = rng.choice(("solve_sum", "filtered_total", "compute_score"))
        buggy_code = (
            f"def {fn_name}(nums: list[int]) -> int:\n"
            f"    return sum(x for x in nums if x % {k_div} == 0)"
        )
        sol_code = (
            f"def {fn_name}(nums: list[int]) -> int:\n"
            f"    return sum(x + {offset} for x in nums if x % {k_div} == 0)"
        )
        prompt = (
            f"Write a Python function `{fn_name}(nums: list[int]) -> int` that returns "
            f"the sum of `(x + {offset})` over all integers `x` in `nums` divisible by `{k_div}`."
        )
        sample_in = [k_div * i for i in range(1, 4)] + [k_div + 1]
        buggy_v = sum(x for x in sample_in if x % k_div == 0)
        expected_v = sum(x + offset for x in sample_in if x % k_div == 0)
        buggy_run = (
            f"{buggy_code}\n"
            f"got = {fn_name}({sample_in!r})\n"
            f"assert got == {expected_v}, f'expected {expected_v}, got {{got}}'\n"
            f"print('OK')"
        )
        ws_sep = "\\" if spec.os_persona == "windows_powershell" else "/"
        buggy_err = (
            f'Traceback (most recent call last):\n'
            f'  File "{spec.workspace_root}{ws_sep}step.py", line 4, in <module>\n'
            f"    assert got == {expected_v}, f'expected {expected_v}, got {{got}}'\n"
            f"AssertionError: expected {expected_v}, got {buggy_v}"
        )
        retry_turn = (format_harness_action("run_python", buggy_run, spec), "Sandbox Output", buggy_err)
        py_code = (
            f"{sol_code}\n"
            f"assert {fn_name}({sample_in!r}) == {expected_v}\n"
            f"assert {fn_name}([]) == 0\n"
            f"print('OK')"
        )
        test_code = (
            f"assert {fn_name}({sample_in!r}) == {expected_v}\n"
            f"assert {fn_name}([]) == 0\n"
            f"assert {fn_name}([{k_div * 5}, {k_div * 5 + 1}]) == {k_div * 5 + offset}\n"
        )
        search_q = "python list comprehension sum modulo"
        ans, gold, verifier = sol_code, "", "code_test"
    else:
        # Multi-turn edge-case error-recovery coding demo: empty-list ZeroDivisionError -> guarded fix
        thresh = rng.randint(0, 4)
        fn_name = rng.choice(("avg_above", "mean_filtered", "floor_avg_gt"))
        buggy_code = (
            f"def {fn_name}(nums: list[int]) -> int:\n"
            f"    kept = [x for x in nums if x > {thresh}]\n"
            f"    return sum(kept) // len(kept)"
        )
        sol_code = (
            f"def {fn_name}(nums: list[int]) -> int:\n"
            f"    kept = [x for x in nums if x > {thresh}]\n"
            f"    return (sum(kept) // len(kept)) if kept else 0"
        )
        prompt = (
            f"Write a Python function `{fn_name}(nums: list[int]) -> int` that returns "
            f"the integer floor average of all integers `x > {thresh}` in `nums`, or `0` if none exist."
        )
        sample_ok = [thresh + 2, thresh - 1, thresh + 6]
        expected_ok = ((thresh + 2) + (thresh + 6)) // 2
        sample_empty = [thresh - 2, thresh]
        buggy_run = (
            f"{buggy_code}\n"
            f"assert {fn_name}({sample_ok!r}) == {expected_ok}\n"
            f"assert {fn_name}({sample_empty!r}) == 0\n"
            f"print('OK')"
        )
        ws_sep = "\\" if spec.os_persona == "windows_powershell" else "/"
        buggy_err = (
            f'Traceback (most recent call last):\n'
            f'  File "{spec.workspace_root}{ws_sep}step.py", line 5, in <module>\n'
            f"    assert {fn_name}({sample_empty!r}) == 0\n"
            f'  File "{spec.workspace_root}{ws_sep}step.py", line 3, in {fn_name}\n'
            f"    return sum(kept) // len(kept)\n"
            f"ZeroDivisionError: integer division or modulo by zero"
        )
        retry_turn = (format_harness_action("run_python", buggy_run, spec), "Sandbox Output", buggy_err)
        py_code = (
            f"{sol_code}\n"
            f"assert {fn_name}({sample_ok!r}) == {expected_ok}\n"
            f"assert {fn_name}({sample_empty!r}) == 0\n"
            f"assert {fn_name}([]) == 0\n"
            f"print('OK')"
        )
        test_code = (
            f"assert {fn_name}({sample_ok!r}) == {expected_ok}\n"
            f"assert {fn_name}({sample_empty!r}) == 0\n"
            f"assert {fn_name}([]) == 0\n"
            f"assert {fn_name}([{thresh + 10}]) == {thresh + 10}\n"
        )
        search_q = "python floor division empty list guard"
        ans, gold, verifier = sol_code, "", "code_test"

    if spec.os_persona == "windows_powershell" and (seed % 4 == 1) and verifier == "math":
        py_code = (
            "from pathlib import Path\n"
            + py_code.replace("print(", "out = str(")
            + "\nPath(r'C:\\Users\\Agent\\workspace\\ans.txt').write_text(out)\n"
            + "print(Path(r'C:\\Users\\Agent\\workspace\\ans.txt').read_text())"
        )

    turns: list[tuple[str, str | None, str | None]] = []
    if use_search:
        hits = kb.search(search_q, top_k=2) if kb is not None else []
        serp = format_search_serp(search_q, hits)
        turns.append((format_harness_action("search_docs", search_q, spec), "Search Results", serp))
    if retry_turn is not None:
        turns.append(retry_turn)
    sandbox_out = "OK" if verifier == "code_test" else ans
    turns.append((format_harness_action("run_python", py_code, spec), "Sandbox Output", sandbox_out))
    turns.append((format_harness_action("submit_answer", ans, spec), None, None))
    return {
        "prompt": prompt,
        "harness": spec,
        "turns": turns,
        "verifier": verifier,
        "gold_answer": gold,
        "test_code": test_code,
        "py_code": py_code,
        "expected_stdout": sandbox_out,
        "submitted_answer": ans,
        "has_error_recovery": retry_turn is not None,
    }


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
    valid_tool_calls: int = 0,
    allow_format_shaping: bool = False,
) -> float:
    """Non-negative RLOO Search-Toll reward preventing lazy abstention and blind guessing.

    - Any explicit `<think>`/`<reasoning>` leak in any assistant turn -> `0.0`
    - Lazy abstention (`len(submitted_answers) == 0`) or multi-submit (`> 1`) -> `0.0`
    - Verified unique correct submission -> `max(min_correct_reward, 1.0 - search_toll * num_searches)`
    - When `allow_format_shaping=True` and a unique non-empty submission is wrong,
      grants protocol-compliance shaping strictly within `[0.10, 0.15]` (`0.10` for
      unique submission, `+0.05` if preceded by valid tool use). Never rewards tool
      calls without a submission, preventing endless tool-loop reward hacking.
    """
    if any(has_explicit_cot_leak(turn) for turn in assistant_turns):
        return 0.0
    if num_searches < 0:
        raise ValueError("num_searches must be non-negative")
    if len(submitted_answers) != 1:
        return 0.0
    raw_sub = submitted_answers[0].strip()
    if not raw_sub:
        return 0.0

    shaping = 0.0
    if allow_format_shaping:
        shaping = 0.10 + (0.05 if valid_tool_calls > 0 else 0.0)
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
            return shaping
        return float(max(min_correct_reward, 1.0 - search_toll * float(num_searches)))

    gold_clean = gold_answer.strip()
    if re.fullmatch(r"[-+]?\d+", gold_clean) and re.fullmatch(r"[-+]?\d+", raw_sub):
        if int(raw_sub) != int(gold_clean):
            return shaping
        return float(max(min_correct_reward, 1.0 - search_toll * float(num_searches)))
    boxed_wrapped = raw_sub if "\\boxed" in raw_sub else f"\\boxed{{{raw_sub}}}"
    if verify_math_answer(boxed_wrapped, gold_clean) < 1.0:
        return shaping
    return float(max(min_correct_reward, 1.0 - search_toll * float(num_searches)))


def update_curriculum_difficulty(
    current_difficulty: int,
    group_rewards: list[float],
    *,
    solve_threshold: float = 0.70,
    fail_threshold: float = 0.50,
) -> tuple[int, bool]:
    """Adjust parametric difficulty to stay at the competence edge (`0 < mean_R < 1`).

    Treats rewards below `fail_threshold` (`0.50`, well above the `<= 0.15` format-shaping cap
    and below `min_correct_reward = 0.70`) as unsolved so difficulty cleanly steps down even
    when `allow_format_shaping=True` awards partial protocol-compliance credit.

    Returns `(next_difficulty, should_train_on_group)`.
    """
    if not group_rewards:
        raise ValueError("group_rewards must be non-empty")
    all_solved = all(r >= solve_threshold for r in group_rewards)
    all_failed = all(r < fail_threshold for r in group_rewards)
    spread = max(group_rewards) - min(group_rewards)
    if all_solved:
        return min(3, current_difficulty + 1), False
    if all_failed:
        return max(1, current_difficulty - 1), False
    return current_difficulty, spread > 1e-7
