"""Deterministic coding-answer extraction, unit-test grading and diagnostics."""
from __future__ import annotations

import ast
import os
import re
import subprocess
import sys
import tempfile
import zlib
from pathlib import Path

from . import profiles

FENCE_RE = re.compile(r"```(?:python|py)?\s*\n(.*?)```", re.DOTALL | re.IGNORECASE)


def extract_code_block(text: str) -> str | None:
    """Return the last fenced Python code block, or a bare Python-looking reply."""
    text = str(text or "")
    blocks = [m.group(1).strip() for m in FENCE_RE.finditer(text)]
    if blocks:
        return blocks[-1] or None
    stripped = text.strip()
    if not stripped or "```" in stripped:
        return None
    try:
        ast.parse(stripped)
    except SyntaxError:
        return None
    return stripped


def detect_looping(text: str, *, window: int = 6000, ratio: float = 0.15) -> bool:
    """Paper looping detector: last 6k chars compress below 15% of their size."""
    tail = str(text or "")[-window:].encode("utf-8", errors="replace")
    if len(tail) < 500:
        return False
    return len(zlib.compress(tail)) / len(tail) < ratio


def detect_cut(text: str, finish_reason: str | None = None, *, thinking: bool = False) -> bool:
    """Cut = hit the token limit. ``content`` excludes the reasoning trace when the
    server's reasoning parser is active, so never require a closing think tag in it."""
    if finish_reason == "length":
        return True
    raw = str(text or "")
    if "```" in raw and not FENCE_RE.search(raw):
        return True
    return False


def _defines_symbol(code: str, symbol: str) -> bool:
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return False
    return any(isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef))
               and n.name == symbol for n in tree.body)


def build_test_script(problem: dict, completion: str) -> str | None:
    """Assemble a self-contained Python test script for a normalized problem."""
    kind = problem.get("kind")
    code = str(completion or "").strip()
    if not code:
        return None
    if kind == "humaneval":
        prompt = problem.get("prompt", "")
        test = problem.get("test", "")
        entry = problem.get("entry_point", "")
        candidate = code if _defines_symbol(code, entry) else prompt + "\n" + code
        return candidate + "\n\n" + test + f"\ncheck({entry})\n"
    if kind == "mbpp":
        imports = "\n".join(problem.get("test_imports") or []) or ""
        setup = problem.get("test_setup_code") or ""
        asserts = "\n".join(problem.get("test_list") or [])
        return "\n".join(x for x in (imports, setup, code, asserts) if x) + "\n"
    if kind == "lcb":
        return code + "\n"
    return None


def run_python_tests(problem: dict, completion: str, *,
                     timeout: float | None = None) -> dict:
    """Run a candidate solution against the problem's unit tests in isolation."""
    source = build_test_script(problem, completion)
    if source is None:
        return {"passed": False, "error": "no candidate code"}
    timeout = timeout or profiles.BUDGETS["test_timeout_seconds"]
    with tempfile.TemporaryDirectory(prefix="srb_test_",
                                     dir=str(profiles.TMP_DIR if profiles.TMP_DIR.is_dir() else None)) as td:
        script = Path(td) / "candidate.py"
        script.write_text(source, encoding="utf-8")
        env = {"PATH": os.environ.get("PATH", ""), "SYSTEMROOT": os.environ.get("SYSTEMROOT", ""),
               "APPDATA": os.environ.get("APPDATA", ""),
               "LOCALAPPDATA": os.environ.get("LOCALAPPDATA", ""),
               "USERPROFILE": os.environ.get("USERPROFILE", ""),
               "TEMP": str(profiles.TMP_DIR), "TMP": str(profiles.TMP_DIR),
               "PYTHONIOENCODING": "utf-8", "PYTHONUTF8": "1"}
        cases = (problem.get("input_output") or {}) if problem.get("kind") == "lcb" else {}
        inputs = (cases.get("inputs") or [])[:2]
        expected = (cases.get("outputs") or [])[:2]
        if inputs:
            results = []
            for inp, exp in zip(inputs, expected):
                stdin = "\n".join(str(x) for x in inp) + "\n" if isinstance(inp, list) else str(inp) + "\n"
                try:
                    proc = subprocess.run([sys.executable, "-B", "-I", str(script)],
                                          input=stdin, capture_output=True, text=True,
                                          encoding="utf-8", errors="replace",
                                          timeout=timeout, cwd=td, env=env)
                    got = proc.stdout.strip()
                    want = str(exp).strip() if not isinstance(exp, list) else "\n".join(str(x) for x in exp).strip()
                    ok = proc.returncode == 0 and got == want
                    results.append({"passed": ok, "error": proc.stderr.strip()[:400] if not ok else ""})
                except subprocess.TimeoutExpired:
                    results.append({"passed": False, "error": "timeout"})
            return {"passed": all(r["passed"] for r in results), "cases": results,
                    "error": next((r["error"] for r in results if r["error"]), "")}
        try:
            proc = subprocess.run([sys.executable, "-B", "-I", str(script)],
                                  capture_output=True, text=True, encoding="utf-8",
                                  errors="replace", timeout=timeout, cwd=td, env=env)
            return {"passed": proc.returncode == 0,
                    "error": (proc.stderr or proc.stdout).strip()[:1000] if proc.returncode != 0 else ""}
        except subprocess.TimeoutExpired:
            return {"passed": False, "error": "timeout"}


def grade_response(problem: dict, response: str, *, finish_reason: str | None = None,
                   thinking: bool = False) -> dict:
    code = extract_code_block(response)
    cut = detect_cut(response, finish_reason, thinking=thinking)
    loop = detect_looping(response)
    if code is None:
        return {"passed": False, "error": "no code block", "cut": cut, "loop": loop}
    result = run_python_tests(problem, code)
    result.update({"cut": cut, "loop": loop})
    return result
