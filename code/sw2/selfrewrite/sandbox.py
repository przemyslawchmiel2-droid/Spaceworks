"""Host side of the persistent, restricted CPU Python edit sandbox."""
from __future__ import annotations

import json
import os
import queue
import subprocess
import sys
import threading
from pathlib import Path

from ..common import Blocked
from . import profiles


class PythonSandbox:
    def __init__(self, base_path: Path | str, overlay_root: Path | str, *,
                 notes_path: Path | None = None, practice: list[dict] | None = None,
                 timeout: float = 60.0, max_norm_ratio: float = 0.1,
                 max_tensors: int | None = None, max_param_fraction: float | None = None,
                 allow_rescale: bool = False):
        profiles.ensure_dirs()
        self.base_path = Path(base_path)
        self.overlay_root = Path(overlay_root)
        self.notes_path = Path(notes_path or (self.overlay_root.parent / "notes.md"))
        self.practice = practice or []
        self.timeout = timeout
        self.max_norm_ratio = max_norm_ratio
        self.max_tensors = max_tensors
        self.max_param_fraction = max_param_fraction
        self.allow_rescale = allow_rescale
        self.reads_dir: Path | None = None
        self.session_dir: Path | None = None
        self.proc: subprocess.Popen | None = None
        self._reader: threading.Thread | None = None
        self._q: queue.Queue = queue.Queue()
        self.runs = 0

    def start(self) -> None:
        if self.proc is not None and self.proc.poll() is None:
            return
        cfg = {"base_path": str(self.base_path), "overlay_root": str(self.overlay_root),
               "notes_path": str(self.notes_path),
               "max_norm_ratio": self.max_norm_ratio, "max_tensors": self.max_tensors,
               "max_param_fraction": self.max_param_fraction,
               "allow_rescale": self.allow_rescale,
               "reads_dir": str(self.reads_dir) if self.reads_dir else "",
               "session_dir": str(self.session_dir) if self.session_dir else ""}
        env = {"PATH": os.environ.get("PATH", ""), "SYSTEMROOT": os.environ.get("SYSTEMROOT", ""),
               "APPDATA": os.environ.get("APPDATA", ""),
               "LOCALAPPDATA": os.environ.get("LOCALAPPDATA", ""),
               "USERPROFILE": os.environ.get("USERPROFILE", ""),
               "TEMP": str(profiles.TMP_DIR), "TMP": str(profiles.TMP_DIR),
               "PYTHONPATH": str(profiles.SW_ROOT), "PYTHONIOENCODING": "utf-8", "PYTHONUTF8": "1",
               "CUDA_VISIBLE_DEVICES": ""}
        self.proc = subprocess.Popen(
            [sys.executable, "-B", "-m", "sw2.selfrewrite.worker", json.dumps(cfg)],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
            text=True, encoding="utf-8", errors="replace", cwd=str(profiles.TMP_DIR), env=env,
            bufsize=1,
        )
        self._q = queue.Queue()

        def _read():
            assert self.proc is not None and self.proc.stdout is not None
            for line in self.proc.stdout:
                self._q.put(line)
            self._q.put(None)

        self._reader = threading.Thread(target=_read, daemon=True)
        self._reader.start()

    def run(self, code: str, *, timeout: float | None = None) -> dict:
        self.start()
        assert self.proc is not None and self.proc.stdin is not None
        limit = timeout or self.timeout
        try:
            self.proc.stdin.write(json.dumps({"code": code}, ensure_ascii=False) + "\n")
            self.proc.stdin.flush()
            line = self._q.get(timeout=limit)
        except queue.Empty:
            self.close()
            return {"ok": False, "error": f"timeout after {limit}s (worker restarted)", "stdout": ""}
        except (BrokenPipeError, OSError) as exc:
            self.close()
            return {"ok": False, "error": f"worker died: {exc}", "stdout": ""}
        if line is None:
            self.close()
            return {"ok": False, "error": "worker exited unexpectedly", "stdout": ""}
        self.runs += 1
        return json.loads(line)

    def close(self) -> None:
        if self.proc is not None and self.proc.poll() is None:
            try:
                subprocess.run(["taskkill", "/PID", str(self.proc.pid), "/T", "/F"],
                               capture_output=True, timeout=10)
            except (OSError, subprocess.TimeoutExpired):
                self.proc.kill()
        if self.proc is not None:
            for stream in (self.proc.stdin, self.proc.stdout, self.proc.stderr):
                try:
                    if stream is not None:
                        stream.close()
                except OSError:
                    pass
        self.proc = None
        self._reader = None
