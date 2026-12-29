"""llama-server target lifecycle and paired generation over base/edited weights."""
from __future__ import annotations

import json
import subprocess
import time
import urllib.error
import urllib.request
from pathlib import Path

from ..common import Blocked, atomic_write
from . import grading, practice, profiles
from .edits import EditOverlay


def cached_generate(target: "LlamaTarget", problem: dict, max_tokens: int, *, tag: str) -> dict:
    """Generate an answer, reusing a cached result when weights/settings/problem match.

    The key includes the caller's weights tag (e.g. 'base|<path>' or 'edit|<digest>'),
    problem id, token budget, sampling settings, thinking mode and reasoning budget.
    """
    import hashlib
    key_src = json.dumps({
        "tag": tag, "id": problem["id"], "max_tokens": int(max_tokens),
        "temperature": profiles.BUDGETS["temperature"],
        "thinking": bool(getattr(target, "thinking", True)),
        "rb": getattr(target, "answer_reasoning_budget", None),
        "seed": practice.problem_seed(problem["id"]),
    }, sort_keys=True)
    key = hashlib.sha256(key_src.encode("utf-8")).hexdigest()[:32]
    path = profiles.STATE_DIR / "cache" / "answers" / f"{key}.json"
    if path.is_file():
        try:
            row = json.loads(path.read_text(encoding="utf-8"))
            if row.get("id") == problem["id"] and "passed" in row:
                return row
        except ValueError:
            pass
    row = target.generate_problem(problem, max_tokens=max_tokens)
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        atomic_write(path, json.dumps(row, sort_keys=True))
    except OSError:
        pass
    return row

SYSTEM_PROMPT = (
    "You are a precise Python coder. Think briefly, then output ONE fenced ```python``` block "
    "containing a complete, runnable solution with all needed imports. No prose after the block."
)


def _http(url: str, payload: dict | None = None, timeout: float = 180.0) -> dict:
    data = None if payload is None else json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json"},
                                 method="POST" if data is not None else "GET")
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    try:
        with opener.open(req, timeout=timeout) as resp:
            return json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        raise Blocked(f"llama-server HTTP {exc.code}: {exc.read().decode('utf-8', errors='replace')[:300]}") from None
    except (urllib.error.URLError, TimeoutError, OSError) as exc:
        raise Blocked(f"llama-server unavailable: {exc}") from None


def problem_prompt(problem: dict) -> str:
    kind = problem.get("kind")
    if kind == "mbpp":
        text = problem.get("text", "")
        code = problem.get("code") or ""
        import re as _re
        m = _re.search(r"def\s+([A-Za-z_]\w*)\s*\(", code)
        name_hint = f" Name the function exactly `{m.group(1)}`." if m else ""
        return ("Write a complete Python function solving this task, including any imports."
                + name_hint + "\n\n" + text)
    if kind == "humaneval":
        return ("Complete the following Python function. Output the entire function definition "
                "(including its signature) in a single ```python``` block.\n\n"
                + problem.get("prompt", ""))
    return ("Write a complete Python program solving this problem. Output it in a single ```python``` block.\n\n"
            + problem.get("prompt", "")[:4000])


class LlamaTarget:
    """Manages one llama-server instance serving a given GGUF on a dedicated port."""

    def __init__(self, model_path: Path | str, *, port: int = profiles.EDITOR_PORT,
                 draft_path: Path | str | None = profiles.DEFAULT_DRAFT_PATH,
                 context_size: int = profiles.CONTEXT_SIZE,
                 alias: str = profiles.MODEL_ALIAS,
                 server_exe: Path | str = profiles.LLAMA_SERVER,
                 thinking: bool = True, answer_reasoning_budget: int | None = None):
        self.model_path = Path(model_path)
        self.draft_path = Path(draft_path) if draft_path else None
        self.port = port
        self.context_size = context_size
        self.alias = alias
        self.server_exe = Path(server_exe)
        self.thinking = thinking
        # None = unrestricted thinking (paper: thinking on, no forced reasoning cap)
        self.answer_reasoning_budget = (None if answer_reasoning_budget is None
                                        else int(answer_reasoning_budget))
        self.proc: subprocess.Popen | None = None
        self.log_path = profiles.TMP_DIR / f"llama_target_{port}.log"

    @property
    def base_url(self) -> str:
        return f"http://127.0.0.1:{self.port}"

    def is_ready(self) -> bool:
        try:
            return str(_http(self.base_url + "/health", None, timeout=1.5).get("status", "ok")) == "ok"
        except Blocked:
            return False

    def start(self, *, wait_seconds: float = 180.0) -> None:
        if self.is_ready():
            return
        profiles.ensure_dirs()
        args = [
            str(self.server_exe), "-m", str(self.model_path), "--alias", self.alias,
            "--host", "127.0.0.1", "--port", str(self.port), "--device", "CUDA0",
            "-ngl", "999", "--ctx-size", str(self.context_size), "--parallel", "1",
            "--batch-size", "512", "--ubatch-size", "256",
            "-ctk", "q4_0", "-ctv", "q4_0", "--flash-attn", "on", "--fit", "off",
            "--no-context-shift", "--jinja",
            "--reasoning", "on" if self.thinking else "off",
            "--chat-template-kwargs", '{"enable_thinking":' + ("true" if self.thinking else "false") + "}",
            "--no-webui",
            "--spec-type", "draft-dflash2", "-md", str(self.draft_path),
            "-ngld", "999", "-ctkd", "q4_0", "-ctvd", "q4_0",
            "--spec-draft-n-max", "7", "--spec-draft-p-min", "0.5",
        ] if self.draft_path and self.draft_path.is_file() else [
            str(self.server_exe), "-m", str(self.model_path), "--alias", self.alias,
            "--host", "127.0.0.1", "--port", str(self.port), "--device", "CUDA0",
            "-ngl", "999", "--ctx-size", str(self.context_size), "--parallel", "1",
            "-ctk", "q4_0", "-ctv", "q4_0", "--flash-attn", "on", "--fit", "off",
            "--no-context-shift", "--jinja",
            "--reasoning", "on" if self.thinking else "off",
            "--chat-template-kwargs", '{"enable_thinking":' + ("true" if self.thinking else "false") + "}",
            "--no-webui",
        ]
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        log = open(self.log_path, "w", encoding="utf-8")
        self.proc = subprocess.Popen(args, stdin=subprocess.DEVNULL, stdout=log,
                                     stderr=subprocess.STDOUT, creationflags=subprocess.CREATE_NEW_PROCESS_GROUP)
        deadline = time.time() + wait_seconds
        while time.time() < deadline:
            if self.proc.poll() is not None:
                raise Blocked(f"llama-server exited early; inspect {self.log_path}")
            if self.is_ready():
                return
            time.sleep(1.0)
        self.stop()
        raise Blocked(f"llama-server did not become ready; inspect {self.log_path}")

    def stop(self) -> None:
        if self.proc is not None and self.proc.poll() is None:
            try:
                subprocess.run(["taskkill", "/PID", str(self.proc.pid), "/T", "/F"],
                               capture_output=True, timeout=15)
            except (OSError, subprocess.TimeoutExpired):
                self.proc.terminate()
        self.proc = None

    def chat(self, messages: list[dict], *, max_tokens: int = 1024,
             temperature: float = 0.6, top_p: float = 0.95, top_k: int = 20,
             seed: int | None = None, reasoning_budget_tokens: int | None = None,
             timeout: float = 240.0) -> dict:
        payload = {
            "model": self.alias, "messages": messages, "max_tokens": max_tokens,
            "temperature": temperature, "top_p": top_p, "top_k": top_k,
            "chat_template_kwargs": {"enable_thinking": bool(self.thinking)},
            "cache_prompt": True,
        }
        if reasoning_budget_tokens is not None:
            payload["reasoning_budget_tokens"] = int(reasoning_budget_tokens)
        if seed is not None:
            payload["seed"] = int(seed)
        res = _http(self.base_url + "/v1/chat/completions", payload, timeout=timeout)
        choice = (res.get("choices") or [{}])[0]
        msg = choice.get("message") or {}
        return {"content": str(msg.get("content") or ""),
                "reasoning_content": str(msg.get("reasoning_content") or ""),
                "finish_reason": choice.get("finish_reason"),
                "usage": res.get("usage") or {}}

    def generate_problem(self, problem: dict, *, max_tokens: int | None = None,
                         seed: int | None = None, temperature: float | None = None) -> dict:
        budget = profiles.BUDGETS
        out = self.chat(
            [{"role": "system", "content": SYSTEM_PROMPT},
             {"role": "user", "content": problem_prompt(problem)}],
            max_tokens=max_tokens or budget["answer_max_tokens"],
            temperature=budget["temperature"] if temperature is None else temperature,
            top_p=budget["top_p"], top_k=budget["top_k"],
            seed=practice.problem_seed(problem["id"]) if seed is None else seed,
            reasoning_budget_tokens=(self.answer_reasoning_budget if self.thinking else 0),
        )
        graded = grading.grade_response(problem, out["content"],
                                        finish_reason=out["finish_reason"], thinking=self.thinking)
        return {"id": problem["id"], "passed": bool(graded["passed"]),
                "error": graded.get("error", ""), "cut": graded.get("cut", False),
                "loop": graded.get("loop", False), "finish_reason": out["finish_reason"],
                "response": out["content"][:8000],
                "reasoning": (out.get("reasoning_content") or "")[:8000],
                "usage": out["usage"]}


class TargetManager:
    """Switches a llama-server between base weights and an overlay's edited GGUF."""

    def __init__(self, base_path: Path | str = profiles.DEFAULT_MODEL_PATH,
                 *, overlay: EditOverlay | None = None, port: int = profiles.EDITOR_PORT,
                 draft_path: Path | str | None = profiles.DEFAULT_DRAFT_PATH,
                 thinking: bool = True):
        self.base_path = Path(base_path)
        self.overlay = overlay
        self.port = port
        self.draft_path = draft_path
        self.thinking = thinking
        self.current: LlamaTarget | None = None
        self.current_path: Path | None = None

    def ensure(self, *, edited: bool = False, out_gguf: Path | None = None) -> LlamaTarget:
        target_path = self.base_path
        if edited:
            if self.overlay is None:
                raise Blocked("No edit overlay configured")
            if not self.overlay.list_edits():
                raise Blocked("Overlay is empty; nothing to materialize")
            target_path = out_gguf or (profiles.TMP_DIR / "active_edited.gguf")
            self.overlay.materialize(target_path)
        if self.current is not None and self.current_path == target_path and self.current.is_ready():
            return self.current
        if self.current is not None:
            self.current.stop()
        self.current = LlamaTarget(target_path, port=self.port, draft_path=self.draft_path,
                                   thinking=self.thinking)
        self.current.start()
        self.current_path = target_path
        return self.current

    def stop(self) -> None:
        if self.current is not None:
            self.current.stop()
            self.current = None
            self.current_path = None


def stop_competing_models(*, exclude_pids: set[int] | None = None) -> list[int]:
    """Stop other llama-server.exe processes so the single 6GB GPU is free."""
    import psutil
    exclude = set(exclude_pids or set()) | {__import__("os").getpid()}
    stopped: list[int] = []
    for proc in psutil.process_iter(["pid", "name"]):
        pid = proc.info.get("pid")
        if pid in exclude or (proc.info.get("name") or "").lower() != "llama-server.exe":
            continue
        try:
            subprocess.run(["taskkill", "/PID", str(pid), "/T", "/F"],
                           capture_output=True, timeout=10)
            stopped.append(pid)
        except (OSError, subprocess.TimeoutExpired, psutil.Error):
            continue
    return stopped
