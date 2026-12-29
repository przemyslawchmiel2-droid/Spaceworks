"""Persistent CPU Python worker for model-authored edit code (JSON-lines RPC)."""
from __future__ import annotations

import contextlib
import io
import json
import os
import sys
import traceback

import numpy as np

from .edits import EditOverlay, helpers_namespace
from .gguf_io import GGUFBase
from .harness import proposal_record, validate_proposal

BLOCKED_IMPORTS = {
    "subprocess", "socket", "requests", "urllib", "http", "ctypes", "multiprocessing",
    "threading", "asyncio", "shutil", "os", "pathlib", "tempfile", "importlib",
    "pickle", "marshal", "torch", "transformers", "llama_cpp", "vllm", "onnxruntime",
}
BLOCKED_NAMES = {
    "eval", "exec", "compile", "__import__", "globals", "locals", "vars", "breakpoint",
    "input", "exit", "quit",
}
BLOCKED_ATTRS = (
    "backward", "autograd", "optim", "requires_grad", "from_pretrained",
    "AutoModel", "subprocess", "Popen", "system", "popen",
)
ALLOWED_IMPORTS = {"numpy", "math", "json", "statistics", "random", "collections",
                   "itertools", "zlib", "re", "hashlib", "fractions", "decimal", "tools"}


def check_code(code: str) -> str | None:
    """Static guard: no gradients, optimizers, model loading, files, processes or network."""
    import ast
    try:
        tree = ast.parse(code)
    except SyntaxError as exc:
        return f"SyntaxError: {exc}"
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                root = alias.name.split(".")[0]
                if root in BLOCKED_IMPORTS or root not in ALLOWED_IMPORTS:
                    return f"Refused import: {alias.name}"
        elif isinstance(node, ast.ImportFrom):
            root = (node.module or "").split(".")[0]
            if root in BLOCKED_IMPORTS or root not in ALLOWED_IMPORTS:
                return f"Refused import from: {node.module}"
        elif isinstance(node, ast.Name) and node.id in BLOCKED_NAMES:
            return f"Refused builtin: {node.id}"
        elif isinstance(node, ast.Attribute) and any(tok in node.attr for tok in BLOCKED_ATTRS):
            return f"Refused attribute: {node.attr}"
    return None


def _run_snippet(code: str, ns: dict, buf: io.StringIO) -> str:
    """Exec code; echo the value of a trailing expression like a REPL."""
    import ast
    tree = ast.parse(code, "<selfrewrite>", "exec")
    if tree.body and isinstance(tree.body[-1], ast.Expr):
        last = tree.body.pop()
        if tree.body:
            exec(compile(tree, "<selfrewrite>", "exec"), ns)
        value = eval(compile(ast.Expression(last.value), "<selfrewrite>", "eval"), ns)
        text = buf.getvalue()
        if value is not None and not text.strip():
            text += repr(value) + "\n"
        return text
    exec(compile(tree, "<selfrewrite>", "exec"), ns)
    return buf.getvalue()


def main() -> None:
    cfg = json.loads(sys.argv[1])
    base = GGUFBase(cfg["base_path"])
    overlay = EditOverlay(
        cfg["overlay_root"], base,
        max_norm_ratio=cfg.get("max_norm_ratio", 0.1),
        max_tensors=cfg.get("max_tensors"),
        max_param_fraction=cfg.get("max_param_fraction"),
    )
    overlay.allow_rescale = bool(cfg.get("allow_rescale", False))
    ns = helpers_namespace(base, overlay)
    reads_dir = cfg.get("reads_dir")

    def load_read(idx=0):
        """Load the arrays saved by a session hidden-state read (op='read')."""
        path = os.path.join(str(reads_dir), f"read_{int(idx)}.npz")
        data = np.load(path, allow_pickle=True)
        return {k: data[k] for k in data.files}

    def list_reads():
        if not reads_dir or not os.path.isdir(str(reads_dir)):
            return []
        out = []
        for fn in os.listdir(str(reads_dir)):
            if fn.startswith("read_") and fn.endswith(".npz"):
                try:
                    out.append(int(fn[5:-4]))
                except ValueError:
                    pass
        return sorted(out)

    def mean_hidden(read_idx, key, indices=None):
        """Mean hidden vector over selected texts of a saved read (per-text mean, then average)."""
        d = load_read(read_idx)
        arr = d[key]
        idxs = list(range(len(arr))) if indices is None else [int(i) for i in indices]
        vecs = []
        for i in idxs:
            a = np.asarray(arr[i], dtype=np.float32)
            if a.ndim == 2:
                a = a.mean(axis=0)
            elif a.ndim != 1:
                raise ValueError(f"unexpected array shape {a.shape} for {key}[{i}]")
            vecs.append(a)
        if not vecs:
            raise ValueError("no texts selected")
        return np.mean(vecs, axis=0).astype(np.float32)

    session_dir = cfg.get("session_dir")

    def _jsonl_rows(name):
        path = os.path.join(str(session_dir), name) if session_dir else ""
        rows = []
        if path and os.path.isfile(path):
            with open(path, encoding="utf-8") as fh:
                for line in fh:
                    if line.strip():
                        try:
                            rows.append(json.loads(line))
                        except ValueError:
                            pass
        return rows

    def census_rows():
        """Graded rows of the starting diagnosis: id, passed, cut, loop, error, response, usage."""
        return _jsonl_rows("census.jsonl")

    def gen_rows(pass_idx):
        """Graded rows of a generate pass (gen_<idx>.jsonl); pass_idx=0 returns the starting census."""
        if int(pass_idx) == 0:
            return _jsonl_rows("census.jsonl")
        return _jsonl_rows(f"gen_{int(pass_idx)}.jsonl")

    practice_list = cfg.get("practice") or []
    if not practice_list:
        try:
            from . import practice as _practice
            practice_list = [{"id": p["id"], "text": p.get("text", "")}
                             for p in _practice.load_split("practice")]
        except Exception:
            practice_list = []

    def sample_practice(n=6, seed=0, exclude=None):
        """Deterministically sample n practice problems (uniformly) excluding given ids."""
        ex = set(str(x) for x in (exclude or []))
        pool = [p for p in practice_list if str(p.get("id")) not in ex]
        if not pool:
            return []
        k = max(1, min(int(n), len(pool)))
        rng = np.random.default_rng(int(seed))
        idx = np.sort(rng.choice(len(pool), size=k, replace=False))
        return [{"id": pool[int(i)]["id"], "text": pool[int(i)].get("text", "")} for i in idx]

    def propose_harness(kind, text):
        """Propose a harness change for future sessions; does not alter this session.

        kind is prompt_addendum, memory_schema, test_plan, or tool_request. The proposal is
        validated against the judge/security exclusions and appended to this session's
        harness_proposals.jsonl. It is committed only if a weight candidate from this same
        session passes the sealed reserved gate and capability/coding checks.
        """
        err = validate_proposal(kind, text)
        if err:
            return f"ERROR: {err} (proposal not recorded)"
        if not session_dir:
            return "ERROR: session directory unavailable (proposal not recorded)"
        rec = proposal_record(kind, text)
        path = os.path.join(str(session_dir), "harness_proposals.jsonl")
        with open(path, "a", encoding="utf-8") as fh:
            fh.write(json.dumps(rec, sort_keys=True, ensure_ascii=False) + "\n")
        return ("harness proposal recorded (pending; accepted only together with a gate-passing, "
                f"capability-accepted candidate): {rec['kind']} {rec['digest'][:16]}")

    ns.update({
        "np": np,
        "notes": (open(cfg["notes_path"], encoding="utf-8").read()
                  if cfg.get("notes_path") and os.path.isfile(cfg["notes_path"]) else ""),
        "practice": practice_list,
        "sample_practice": sample_practice,
        "load_read": load_read, "list_reads": list_reads, "mean_hidden": mean_hidden,
        "census_rows": census_rows, "gen_rows": gen_rows,
        "propose_harness": propose_harness,
    })
    # Make the helper namespace importable as `tools` (models often write
    # `from tools import load, save_edit`); it exposes only the same helpers.
    import types as _types
    _tools = _types.ModuleType("tools")
    for _k, _v in ns.items():
        setattr(_tools, _k, _v)
    sys.modules["tools"] = _tools
    notes_path = cfg.get("notes_path")
    for line in sys.stdin:
        if not line.strip():
            continue
        try:
            req = json.loads(line)
            code = str(req.get("code") or "")
            reason = check_code(code)
            buf = io.StringIO()
            if reason:
                out = {"ok": False, "error": reason, "stdout": ""}
            else:
                try:
                    with contextlib.redirect_stdout(buf):
                        text = _run_snippet(code, ns, buf)
                    if notes_path and isinstance(ns.get("notes"), str):
                        with open(notes_path, "w", encoding="utf-8") as fh:
                            fh.write(ns["notes"])
                    out = {"ok": True, "stdout": text[:10000], "error": ""}
                except Exception as exc:
                    out = {"ok": False, "stdout": buf.getvalue()[:10000],
                           "error": f"{type(exc).__name__}: {exc}"[:2000]}
        except Exception as exc:
            out = {"ok": False, "stdout": "", "error": f"worker: {type(exc).__name__}: {exc}"[:1000]}
        print(json.dumps(out, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
