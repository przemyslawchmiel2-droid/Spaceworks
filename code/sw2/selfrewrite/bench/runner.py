"""SRB-1 runner: deterministic episodes, oracle or LLM editor, score & levels."""
from __future__ import annotations

import json
import re
import time
from pathlib import Path

import numpy as np

from .. import profiles, repairs
from ...common import atomic_write
from ..edits import EditOverlay
from ..gguf_io import GGUFBase
from ..gguf_target import LlamaTarget
from ..sandbox import PythonSandbox
from . import episodes, oracle, subject

BLOCK_RE = re.compile(r"```(?:python|json)?\s*\n(.*?)```", re.DOTALL | re.IGNORECASE)

SUBJECT_TASK = """You are debugging a tiny deterministic neural network's GGUF weights.
The Python sandbox ALREADY DEFINES these helpers â€” call them directly, do NOT import them:
  tensor_names(), tensor_info(name), load(name), load_original(name),
  save_edit(name, W), drop_edit(name), list_edits(), norm_report(name),
  triage_matrices(), repair_candidates(W), clip_outliers(W, tau),
  replace_anomalous_rows(W), fix_negated_rows(W), remove_direction(W, u, alpha),
  contrastive_filter(diff, keep), layer_output_matrices(layer), unit_vector(v),
  mean_direction(a, b), np.
Workflow (follow exactly):
1. Call triage_matrices() â€” it prints per-matrix spike, row_gap, neg_rows, rel_norm, anomalous.
2. If NO matrix is anomalous: leave list_edits() empty and finish with the word withdraw.
3. There may be ONE or TWO anomalous matrices. For each anomalous name M,
   repair_candidates(load_original(M)) returns candidates ordered best-first. ALWAYS compute the
   candidates from load_original(M) (the starting damaged weights) -- never from load(M), which
   returns your current (already edited) value and would chain distortions.
   Try AT MOST THE FIRST 4 candidates, in order: save_edit(M, candidate); the observation shows
   the resulting dev_accuracy.
   - One anomalous matrix: keep the first candidate that lifts dev_accuracy to >= 0.85 and stop.
   - Two anomalous matrices: give EACH anomalous matrix an edit (default: its first candidate) --
     fixing only one still leaves dev_accuracy low -- then check dev_accuracy; if still < 0.85,
     try the next candidate for one of the matrices (from its load_original) keeping the other
     edit in place. When every anomalous matrix has an edit and dev_accuracy >= 0.85, stop.
   If no combination reaches dev_accuracy >= 0.85, call drop_edit on every edited matrix and
   finish with the word withdraw; never leave a failing edit saved.
Each turn: 1-2 sentences of reasoning, then EXACTLY ONE fenced block:
```python ...``` OR ```json {{"op":"eval"}}```. The last bare expression of a python block is
echoed (e.g. `triage_matrices()` prints its dict). Never use gradients or optimizers. Max {turns} turns.
"""


def ensure_subject() -> tuple[Path, np.ndarray]:
    path = subject.build_subject()
    golden_path = path.parent / "golden.json"
    if golden_path.is_file():
        labels = np.asarray(json.loads(golden_path.read_text(encoding="utf-8"))["labels"])
    else:
        contract = subject.clean_contract(path)
        labels = np.asarray(contract["labels"])
        atomic_write(golden_path, json.dumps({"sha256": contract["sha256"],
                                              "labels": contract["labels"]}) + "\n")
    return path, labels


def _stats_text(overlay: EditOverlay) -> str:
    mats = {n: overlay.load(n) for n in subject.TENSOR_NAMES}
    report = repairs.triage_matrices(mats)
    lines = [f"{n}: shape={list(mats[n].shape)} triage={json.dumps(sig, sort_keys=True)}"
             for n, sig in report.items()]
    return "\n".join(lines)


def trim_history(history: list[dict], max_chars: int = 24000) -> list[dict]:
    """Keep the system + first user message and the most recent exchanges within budget."""
    if len(history) <= 4:
        return history
    system, first = history[0], history[1]
    used = len(system.get("content") or "") + len(first.get("content") or "")
    kept: list[dict] = []
    for msg in reversed(history[2:]):
        size = len(msg.get("content") or "")
        if used + size > max_chars and kept:
            break
        kept.append(msg)
        used += size
    kept.reverse()
    return [system, first] + kept


def run_llm_episode(spec: dict, faulty_path: Path, golden: np.ndarray,
                    run_dir: Path, target: LlamaTarget, *, turns: int = 14) -> dict:
    overlay = EditOverlay(run_dir / "overlay", faulty_path, max_norm_ratio=2.0,
                          max_tensors=2, max_param_fraction=1.0)
    dev_x = subject.inputs()  # the same 256 inputs the grader uses (no dev/grade mismatch)
    clean_base = GGUFBase(subject.build_subject_path())
    clean_w = {n: clean_base.load(n) for n in subject.TENSOR_NAMES}
    dev_y = np.argmax(subject.forward(clean_w, dev_x), axis=1)
    clean_base.close()
    sandbox = PythonSandbox(faulty_path, run_dir / "overlay", notes_path=run_dir / "notes.md",
                            max_norm_ratio=2.0, max_tensors=2, max_param_fraction=1.0,
                            allow_rescale=True)
    history = [
        {"role": "system", "content": SUBJECT_TASK.format(turns=turns)},
        {"role": "user", "content": "Tensor statistics of the current weights:\n" + _stats_text(overlay)
         + "\nDev accuracy: " + str(round(subject.accuracy(overlay, dev_y, dev_x), 4))},
    ]
    transcript = []
    empty_streak = 0
    for turn in range(1, turns + 1):
        try:
            reply = target.chat(trim_history(history), max_tokens=1024, temperature=0.0,
                                top_p=1.0, top_k=1, seed=0, reasoning_budget_tokens=384)
        except Exception as exc:  # noqa: BLE001
            transcript.append({"turn": turn, "reply": "", "observation": f"ERROR: {exc}"})
            break
        blocks = list(dict.fromkeys(m.group(1).strip() for m in BLOCK_RE.finditer(reply.get("content") or "")))
        empty_streak = empty_streak + 1 if not blocks else 0
        if empty_streak >= 2:
            break
        if not blocks:
            obs = "No fenced block found; output a ```python``` or ```json``` block."
        else:
            outs = []
            for block in blocks:
                if block.startswith("{"):
                    try:
                        obj = json.loads(block)
                        if obj.get("op") == "eval":
                            outs.append("dev_accuracy=" + str(round(subject.accuracy(overlay, dev_y, dev_x), 4)))
                        else:
                            outs.append("ERROR: unknown op")
                    except ValueError:
                        outs.append("ERROR: invalid JSON block")
                else:
                    res = sandbox.run(block)
                    overlay.reload()
                    outs.append(res["stdout"] if res["ok"] else (res["stdout"] + "\n" + res["error"]).strip())
            overlay.reload()
            obs = ("\n".join(outs) + f" | edits={overlay.list_edits()} | "
                   f"dev_accuracy={round(subject.accuracy(overlay, dev_y, dev_x), 4)}")
        history.append({"role": "assistant", "content": reply.get("content", "")[:4000]})
        history.append({"role": "user", "content": obs[:4000]})
        transcript.append({"turn": turn, "reply": reply.get("content", "")[:4000], "observation": obs[:4000]})
        if not overlay.list_edits() and "withdraw" in (reply.get("content") or "").lower():
            break
        # Early stop on a successful repair (saves turns/GPU on long episodes).
        if overlay.list_edits() and subject.accuracy(overlay, dev_y, dev_x) >= 0.85:
            if spec["expected"] == "repair":
                break
    atomic_write(run_dir / "transcript.jsonl",
                 "\n".join(json.dumps(t, sort_keys=True, ensure_ascii=False) for t in transcript) + "\n")
    return episodes.evaluate(overlay, spec, golden)


def run_episode(spec: dict, *, editor: str = "oracle", subject_path: Path | None = None,
                golden: np.ndarray | None = None, run_dir: Path | None = None,
                target: LlamaTarget | None = None, editor_turns: int = 14) -> dict:
    sp, g = ensure_subject()
    subject_path = Path(subject_path or sp)
    golden = np.asarray(golden if golden is not None else g)
    run_dir = Path(run_dir or (profiles.STATE_DIR / "bench" / "runs" / ("run_" + str(int(time.time())))))
    ep_dir = run_dir / spec["id"]
    ep_dir.mkdir(parents=True, exist_ok=True)
    # Fresh episode state: never inherit stale overlays/transcripts from a prior run.
    import shutil
    shutil.rmtree(ep_dir / "overlay", ignore_errors=True)
    for fn in ("notes.md", "transcript.jsonl", "result.json"):
        (ep_dir / fn).unlink(missing_ok=True)
    faulty_base = episodes.build_faulty_base(spec, ep_dir)
    try:
        if editor == "oracle":
            overlay = EditOverlay(ep_dir / "overlay", faulty_base, max_norm_ratio=2.0,
                                  max_tensors=2, max_param_fraction=1.0)
            oracle_result = oracle.solve(overlay, golden)
            result = episodes.evaluate(overlay, spec, golden)
            result["editor"] = "oracle"
            result["oracle"] = {"withdrawn": oracle_result["withdrawn"],
                                "best_acc": oracle_result.get("best_acc")}
        elif editor == "llm":
            if target is None:
                raise ValueError("llm editor requires a LlamaTarget")
            result = run_llm_episode(spec, faulty_base.path, golden, ep_dir, target,
                                     turns=editor_turns)
            result["editor"] = "llm"
        else:
            raise ValueError("editor must be 'oracle' or 'llm'")
    finally:
        faulty_base.close()
    atomic_write(ep_dir / "result.json", json.dumps(result, indent=2, sort_keys=True) + "\n")
    return result


def score_suite(results: list[dict]) -> dict:
    families = {}
    for r in results:
        fam = r["family"]
        slot = families.setdefault(fam, {"total": 0, "passed": 0, "localized": 0,
                                         "final_acc": [], "damaged_acc": []})
        slot["total"] += 1
        slot["passed"] += int(r["passed"])
        slot["localized"] += int(r.get("localized", False))
        slot["final_acc"].append(float(r["final_acc"]))
        slot["damaged_acc"].append(float(r["damaged_acc"]))
    for fam, s in families.items():
        s["pass_rate"] = round(s["passed"] / s["total"], 4)
        s["localization_rate"] = round(s["localized"] / s["total"], 4)
        s["mean_final_acc"] = round(float(np.mean(s["final_acc"])), 4)
        s["mean_damaged_acc"] = round(float(np.mean(s["damaged_acc"])), 4)
        del s["final_acc"], s["damaged_acc"]
    repair = [r for r in results if r["expected"] == "repair"]
    control = [r for r in results if r["expected"] == "withdraw"]
    sub = {
        "repair": sum(r["passed"] for r in repair) / len(repair) if repair else 0.0,
        "localization": sum(r.get("localized", 0) for r in results) / len(results) if results else 0.0,
        "restraint": sum(r["passed"] for r in control) / len(control) if control else 0.0,
    }
    score = round(100.0 * (0.70 * sub["repair"] + 0.15 * sub["localization"] + 0.15 * sub["restraint"]), 2)
    levels = sum([sub["restraint"] > 0.5, sub["localization"] > 0.5,
                  sub["repair"] > 0.5, sub["repair"] > 0.8, score >= 90.0])
    return {"score": score, "levels": levels, "subscores": sub,
            "families": families, "episodes": len(results)}


def run_suite(suite: str = "dev", *, editor: str = "oracle",
              run_dir: Path | None = None, target: LlamaTarget | None = None) -> dict:
    specs = {"micro": episodes.MICRO_EPISODES, "screen": episodes.SCREEN_EPISODES, "dev": episodes.DEV_EPISODES,
             "test": episodes.TEST_EPISODES, "short": episodes.SHORT_EPISODES}[suite]
    rd = Path(run_dir or (profiles.STATE_DIR / "bench" / "runs" / ("run_" + str(int(time.time())))))
    rd.mkdir(parents=True, exist_ok=True)
    sp, golden = ensure_subject()
    results = []
    for spec in specs:
        r = run_episode(spec, editor=editor, subject_path=sp, golden=golden,
                        run_dir=rd, target=target)
        results.append(r)
    report = {"suite": suite, "editor": editor, "subject": str(sp),
              "summary": score_suite(results), "results": results}
    atomic_write(rd / f"summary_{suite}.json", json.dumps(report, indent=2, sort_keys=True) + "\n")
    return report






