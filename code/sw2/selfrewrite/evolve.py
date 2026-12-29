r"""Continuous evolution driver for the self-rewrite child.

Runs capability-loop cycles back to back against the child's persistent
``LifeStore`` current weights, so accepted edits accumulate across restarts
and the child keeps evolving without a human relaunching it. Stops when an
operator creates ``state/selfrewrite/life/STOP`` (or after ``cycles``).
"""
from __future__ import annotations

import json
import time
from pathlib import Path

from ..common import atomic_write
from . import profiles
from .life import LifeStore
from .loops import CapabilityLoop


def evolve(*, generations_per_cycle: int = 1, cycles: int | None = None,
           min_gain: float = 5.0, sleep_seconds: float = 5.0,
           hidden_test_every: int = 0, max_cycles: int | None = None,
           screen_suite: str = "short", session_budgets: dict | None = None,
           guard_limit: int = 16) -> dict:
    life = LifeStore()
    life.ensure_genesis(profiles.DEFAULT_MODEL_PATH)
    run_root = profiles.STATE_DIR / "evolve"
    run_root.mkdir(parents=True, exist_ok=True)
    status_path = run_root / "status.json"
    log_path = run_root / "cycles.jsonl"
    started = time.time()
    done = 0
    history: list[dict] = []
    limit = cycles if cycles is not None else max_cycles
    while True:
        if life.stop_requested():
            break
        if limit is not None and done >= limit:
            break
        loop_id = f"evolve_{int(time.time())}_{done:03d}"
        do_hidden = bool(hidden_test_every) and (done % hidden_test_every == 0)
        loop = CapabilityLoop(loop_id=loop_id, generations=generations_per_cycle,
                              min_gain=min_gain, resume=True, life=life,
                              hidden_test=do_hidden, screen_suite=screen_suite,
                              session_budgets=session_budgets, guard_limit=guard_limit)
        rec: dict = {"cycle": done, "loop_id": loop_id, "started_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                     "resumed_from": (life.current() or {}).get("candidate_id")}
        try:
            summary = loop.run()
            rec.update({"ok": True, "best": summary.get("best"),
                        "wall_seconds": summary.get("wall_seconds")})
        except Exception as exc:  # noqa: BLE001
            rec.update({"ok": False, "error": f"{type(exc).__name__}: {exc}"[:400]})
        history.append(rec)
        with log_path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(rec, sort_keys=True) + "\n")
        atomic_write(status_path, json.dumps(
            {"started_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.localtime(started)),
             "cycles_done": done + 1, "stop_requested": life.stop_requested(),
             "current": life.current(), "last": rec}, indent=2, sort_keys=True) + "\n")
        done += 1
        if limit is not None and done >= limit:
            break
        if life.stop_requested():
            break
        if sleep_seconds > 0:
            time.sleep(sleep_seconds)
    result = {"cycles_done": done, "stop_requested": life.stop_requested(),
              "current": life.current(), "history": history,
              "wall_seconds": round(time.time() - started, 1)}
    atomic_write(run_root / "last_run.json", json.dumps(result, indent=2, sort_keys=True) + "\n")
    return result

