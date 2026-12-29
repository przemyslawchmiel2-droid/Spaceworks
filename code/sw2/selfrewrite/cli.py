"""CLI for the self-rewrite subsystem.

Examples:
  python -B -m sw2.selfrewrite.cli download
  python -B -m sw2.selfrewrite.cli status
  python -B -m sw2.selfrewrite.cli bench --editor oracle --suite dev
  python -B -m sw2.selfrewrite.cli session --mode repair --damage-seed demo1
  python -B -m sw2.selfrewrite.cli capability-loop --generations 3
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from . import datasets, practice, profiles
from .bench import runner as bench_runner
from .edits import EditOverlay
from .gguf_io import GGUFBase
from .gguf_target import LlamaTarget, TargetManager, stop_competing_models
from .loops import CapabilityLoop
from .sandbox import PythonSandbox
from .session import Session


def main(argv=None) -> int:
    p = argparse.ArgumentParser(prog="sw2.selfrewrite")
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("download")
    sub.add_parser("status")
    pb = sub.add_parser("bench")
    pb.add_argument("--editor", choices=["oracle", "llm"], default="oracle")
    pb.add_argument("--suite", choices=["micro", "short", "dev", "test"], default="dev")
    ps = sub.add_parser("session")
    ps.add_argument("--mode", choices=["task_improve", "repair"], default="task_improve")
    ps.add_argument("--damage-seed", default=None)
    ps.add_argument("--out", default=None)
    ps.add_argument("--no-draft", action="store_true")
    pc = sub.add_parser("capability-loop")
    pc.add_argument("--generations", type=int, default=profiles.CAPABILITY_DEFAULTS["generations"])
    pc.add_argument("--min-gain", type=float, default=5.0)
    pc.add_argument("--loop-id", default=None)
    pc.add_argument("--resume", action="store_true")
    pc.add_argument("--screen-suite", choices=["micro", "screen", "short", "dev"], default="short")
    pc.add_argument("--fast-budgets", action="store_true")
    pc.add_argument("--no-hidden-test", action="store_true")
    pe = sub.add_parser("evolve")
    pe.add_argument("--generations-per-cycle", type=int, default=1)
    pe.add_argument("--cycles", type=int, default=None)
    pe.add_argument("--min-gain", type=float, default=5.0)
    pe.add_argument("--sleep", type=float, default=5.0)
    pe.add_argument("--hidden-test-every", type=int, default=0)
    pe.add_argument("--screen-suite", choices=["micro", "screen", "short", "dev"], default="short")
    pe.add_argument("--fast-budgets", action="store_true")
    pl = sub.add_parser("life")
    pl.add_argument("--stop", action="store_true")
    pl.add_argument("--clear-stop", action="store_true")
    args = p.parse_args(argv)

    if args.cmd == "download":
        print(json.dumps(datasets.download_all(), indent=2))
        return 0
    if args.cmd == "status":
        print(json.dumps({
            "datasets": practice.summary(),
            "datasets_dir": str(profiles.DATASETS_DIR),
            "state_dir": str(profiles.STATE_DIR),
            "base_model": str(profiles.DEFAULT_MODEL_PATH),
            "base_exists": profiles.DEFAULT_MODEL_PATH.is_file(),
            "budgets": profiles.BUDGETS,
        }, indent=2))
        return 0
    if args.cmd == "bench":
        report = bench_runner.run_suite(args.suite, editor=args.editor)
        print(json.dumps({"suite": args.suite, "editor": args.editor,
                          "summary": report["summary"]}, indent=2))
        return 0
    if args.cmd == "session":
        profiles.ensure_dirs()
        stop_competing_models()
        out = Path(args.out or (profiles.STATE_DIR / "sessions" / ("session_" + str(int(__import__("time").time())))))
        out.mkdir(parents=True, exist_ok=True)
        overlay = EditOverlay(out / "overlay", profiles.DEFAULT_MODEL_PATH,
                              max_norm_ratio=2.0 if args.mode == "repair" else 0.1)
        overlay.allow_rescale = (args.mode == "repair")
        manager = TargetManager(profiles.DEFAULT_MODEL_PATH, overlay=overlay,
                                draft_path=None if args.no_draft else profiles.DEFAULT_DRAFT_PATH)
        sandbox = PythonSandbox(profiles.DEFAULT_MODEL_PATH, out / "overlay", notes_path=out / "notes.md", timeout=120.0)
        try:
            manager.ensure(edited=(args.mode == "repair" and bool(overlay.list_edits())))
            result = Session(overlay, manager, sandbox, run_dir=out,
                             mode=args.mode, damage_seed=args.damage_seed).run()
        finally:
            manager.stop()
            sandbox.close()
        print(json.dumps(result, indent=2, sort_keys=True))
        return 0
    if args.cmd == "capability-loop":
        loop = CapabilityLoop(generations=args.generations, min_gain=args.min_gain,
                              loop_id=args.loop_id, resume=args.resume,
                              screen_suite=args.screen_suite,
                              session_budgets=profiles.FAST_BUDGETS if args.fast_budgets else None,
                              hidden_test=not args.no_hidden_test)
        print(json.dumps(loop.run(), indent=2, sort_keys=True))
        return 0
    if args.cmd == "evolve":
        from .evolve import evolve
        result = evolve(generations_per_cycle=args.generations_per_cycle,
                        cycles=args.cycles, min_gain=args.min_gain,
                        sleep_seconds=args.sleep, hidden_test_every=args.hidden_test_every,
                        screen_suite=args.screen_suite,
                        session_budgets=profiles.FAST_BUDGETS if args.fast_budgets else None)
        print(json.dumps(result, indent=2, sort_keys=True))
        return 0
    if args.cmd == "life":
        from .life import LifeStore
        life = LifeStore()
        life.ensure_genesis(profiles.DEFAULT_MODEL_PATH)
        if args.stop:
            life.request_stop()
        if args.clear_stop:
            life.clear_stop()
        print(json.dumps({"genesis": json.loads(life.genesis_path.read_text(encoding="utf-8"))
                          if life.genesis_path.is_file() else None,
                          "current": life.current(),
                          "stop_requested": life.stop_requested()}, indent=2, sort_keys=True))
        return 0
    return 1


if __name__ == "__main__":
    raise SystemExit(main())



