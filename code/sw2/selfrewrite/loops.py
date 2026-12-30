"""Task loop + capability bootstrapping loop (hill-climb on SRB-1 fitness)."""
from __future__ import annotations

import json
import time
from dataclasses import dataclass, asdict, field
from pathlib import Path

from ..common import Blocked, atomic_write
from ..kernel.event_store import EventStore
from . import practice, profiles
from .audit import AuditChain
from .bench import episodes as bench_episodes, runner as bench_runner, subject
from .board import PeerBoard
from .edits import EditOverlay
from .harness import HarnessStore
from .life import LifeStore
from .gguf_target import LlamaTarget, TargetManager, cached_generate, stop_competing_models
from .sandbox import PythonSandbox
from .session import Session


EMPTY_OVERLAY_DIGEST = "44136fa355b3678a1146ad16f7e8649e94fb4fc21fe77e8310c060f61caaff8a"  # sha256("{}")


def has_real_edits(candidate: Candidate) -> bool:
    return bool(candidate.gate_submitted
                and candidate.overlay_digest
                and candidate.overlay_digest != EMPTY_OVERLAY_DIGEST)


@dataclass
class Candidate:
    id: str
    parent_id: str | None
    gguf_path: str
    overlay_root: str
    overlay_digest: str
    srb_short: float | None = None
    srb_dev: float | None = None
    srb_test: float | None = None
    coding_guard: float | None = None
    gate_submitted: bool = False
    gate_paired: dict | None = None
    attempted_digest: str = ""
    gate_reason: str = ""
    harness_digest: str = ""
    harness_proposals: list[dict] = field(default_factory=list)
    capability: float | None = None
    accepted: bool = False


def _events(root: Path, event_type: str, payload: dict) -> None:
    try:
        EventStore(root).append("G-SELFREWRITE", "kernel", event_type, payload)
    except Blocked:
        pass


def eval_srb_llm(target: LlamaTarget, suite: str, run_dir: Path,
                 *, editor_turns: int = 12) -> dict:
    """Evaluate an editor model on an SRB-1 suite (deterministic grading)."""
    specs = {"micro": bench_episodes.MICRO_EPISODES,
             "screen": bench_episodes.SCREEN_EPISODES,
             "short": bench_episodes.SHORT_EPISODES,
             "dev": bench_episodes.DEV_EPISODES,
             "test": bench_episodes.TEST_EPISODES}[suite]
    sp, golden = bench_runner.ensure_subject()
    rd = Path(run_dir)
    rd.mkdir(parents=True, exist_ok=True)
    results = []
    editor_turns = 8 if suite == "micro" else editor_turns
    for spec in specs:
        r = bench_runner.run_episode(spec, editor="llm", subject_path=sp, golden=golden,
                                     run_dir=rd, target=target, editor_turns=editor_turns)
        results.append(r)
    report = bench_runner.score_suite(results)
    atomic_write(rd / f"srb_{suite}.json",
                 json.dumps({"suite": suite, "summary": report, "results": results},
                            indent=2, sort_keys=True) + "\n")
    return report


def eval_coding_guard(manager: TargetManager, *, limit: int = 16) -> dict:
    target = manager.ensure(edited=False)
    problems = practice.load_split("guard")[:limit]
    tag = ("base|" + str(manager.base_path)) if not manager.overlay else ("edit|" + manager.overlay.digest())
    rows = [cached_generate(target, p, int(profiles.BUDGETS["answer_max_tokens"]), tag=tag)
            for p in problems]
    from . import stats
    return {"n": len(rows), "accuracy": round(stats.score_pass_rate([r["passed"] for r in rows]), 4),
            "cut": sum(1 for r in rows if r["cut"])}


class CapabilityLoop:
    """Hill-climb: self-edit proposals -> SRB-1 fitness -> keep promising checkpoints."""

    def __init__(self, root: Path | None = None, *, base_model: Path | str = profiles.DEFAULT_MODEL_PATH,
                 draft_path: Path | str | None = profiles.DEFAULT_DRAFT_PATH,
                 loop_id: str | None = None, generations: int | None = None,
                 min_gain: float = 5.0, start_server: bool = True,
                 resume: bool = False, life: LifeStore | None = None,
                 hidden_test: bool = True, state_dir: Path | str | None = None,
                 screen_suite: str = "short", session_budgets: dict | None = None,
                 guard_limit: int = 16, harness_store: HarnessStore | None = None):
        profiles.ensure_dirs()
        self.root = Path(root or profiles.SW_ROOT)
        self.state_dir = Path(state_dir or profiles.STATE_DIR)
        self.base_model = Path(base_model)
        self.draft_path = draft_path
        self.loop_id = loop_id or ("loop_" + str(int(time.time())))
        self.run_dir = self.state_dir / "capability" / self.loop_id
        self.run_dir.mkdir(parents=True, exist_ok=True)
        self.harness_store = harness_store or HarnessStore(self.state_dir / "harness")
        self.audit = AuditChain(self.state_dir / "audit")
        self.generations = generations or profiles.CAPABILITY_DEFAULTS["generations"]
        self.min_gain = min_gain
        self.start_server = start_server
        self.screen_suite = screen_suite
        self.session_budgets = session_budgets
        self.guard_limit = guard_limit
        self.candidates: list[Candidate] = []
        self.editor: LlamaTarget | None = None
        self.board = PeerBoard(self.run_dir / "board.jsonl")
        self.hidden_test = hidden_test
        self.life = life if life is not None else (LifeStore() if resume else None)
        self.resume_state: dict | None = None
        if self.life is not None:
            self.life.ensure_genesis(profiles.DEFAULT_MODEL_PATH)
            cur = self.life.current()
            if resume and cur and Path(cur.get("gguf_path", "")).is_file():
                self.resume_state = cur
                self.base_model = Path(cur["gguf_path"])

    def _serve_srb(self, candidate: Candidate, suite: str, tag: str) -> dict:
        """SRB-1 uses the candidate's own weights as the editor."""
        if self.start_server:
            stop_competing_models()
        manager = TargetManager(candidate.gguf_path, port=profiles.EDITOR_PORT,
                                draft_path=self.draft_path)
        target = manager.ensure(edited=False)
        try:
            return eval_srb_llm(target, suite, self.run_dir / tag)
        finally:
            manager.stop()

    def _propose(self, parent: Candidate, generation: int, proposal: int) -> Candidate:
        prop_dir = self.run_dir / f"g{generation:02d}" / f"p{proposal}"
        prop_dir.mkdir(parents=True, exist_ok=True)
        overlay = EditOverlay(prop_dir / "overlay", parent.gguf_path)
        manager = TargetManager(parent.gguf_path, overlay=overlay, port=profiles.EDITOR_PORT,
                                draft_path=self.draft_path)
        sandbox = PythonSandbox(parent.gguf_path, prop_dir / "overlay",
                                notes_path=prop_dir / "notes.md", timeout=120.0)
        try:
            manager.ensure(edited=False)
            session = Session(overlay, manager, sandbox, run_dir=prop_dir / "session",
                              mode="task_improve", budgets=self.session_budgets,
                              harness_store=self.harness_store)
            session.peer_notes = self.board.render(6)
            result = session.run()
        finally:
            manager.stop()
            sandbox.close()
        overlay.reload()
        gate = result.get("gate") or {}
        submitted = bool(gate.get("submitted"))
        paired = gate.get("paired") if isinstance(gate.get("paired"), dict) else None
        attempted = gate.get("attempted") if isinstance(gate.get("attempted"), dict) else {}
        attempted_digest = str(attempted.get("digest") or "")
        gate_reason = str(gate.get("reason") or "")
        if submitted and overlay.list_edits():
            cguf = prop_dir / "candidate.gguf"
            overlay.materialize(cguf)
            cand_gguf = cguf
        else:
            cand_gguf = Path(parent.gguf_path)  # unchanged weights: no 2.3 GB copy
        proposals = list(result.get("harness_proposals") or [])
        cand = Candidate(
            id=f"g{generation:02d}p{proposal}", parent_id=parent.id,
            gguf_path=str(cand_gguf), overlay_root=str(prop_dir / "overlay"),
            overlay_digest=overlay.digest(), gate_submitted=submitted,
            gate_paired=paired, attempted_digest=attempted_digest, gate_reason=gate_reason,
            harness_digest=str(result.get("harness_digest") or self.harness_store.digest()),
            harness_proposals=proposals,
        )
        if proposals:
            self.harness_store.log_proposed(proposals, loop_id=self.loop_id, candidate_id=cand.id)
            self.board.post("session", "harness-proposed",
                            f"{cand.id}: {len(proposals)} harness proposal(s): "
                            + "; ".join(f"[{p.get('kind')}] {p.get('text')}" for p in proposals)[:900],
                            {"candidate": cand.id, "digests": [p.get("digest") for p in proposals]})
        atomic_write(prop_dir / "candidate.json",
                     json.dumps({"candidate": asdict(cand), "session": result},
                                indent=2, sort_keys=True) + "\n")
        return cand

    def run(self) -> dict:
        started = time.time()
        base_dir = self.run_dir / "base"
        base_dir.mkdir(parents=True, exist_ok=True)
        base = Candidate(id="base", parent_id=None, gguf_path=str(self.base_model),
                         overlay_root=str(base_dir / "overlay"),
                         overlay_digest=(self.resume_state or {}).get("overlay_digest", "")
                         if self.resume_state else "")
        atomic_write(base_dir / "candidate.json", json.dumps(asdict(base), indent=2) + "\n")
        self.candidates.append(base)
        # Resume/caching: reuse a screen score already measured for these exact base weights.
        suite_map = {"micro": bench_episodes.MICRO_EPISODES,
                     "screen": bench_episodes.SCREEN_EPISODES,
                     "short": bench_episodes.SHORT_EPISODES,
                     "dev": bench_episodes.DEV_EPISODES,
                     "test": bench_episodes.TEST_EPISODES}
        suite_ids = [e["id"] for e in suite_map.get(self.screen_suite, [])]
        cache_path = self.state_dir / "bench" / f"base_screen_{self.screen_suite}.json"
        cached = None
        if not self.resume_state and cache_path.is_file():
            try:
                c = json.loads(cache_path.read_text(encoding="utf-8"))
                if (c.get("model") == str(self.base_model) and c.get("suite") == self.screen_suite
                        and c.get("suite_ids") == suite_ids
                        and c.get("bench_version") == bench_episodes.BENCH_VERSION):
                    cached = float(c["score"])
            except (ValueError, KeyError):
                cached = None
        if self.resume_state and self.resume_state.get("srb_short") is not None:
            base.srb_short = float(self.resume_state["srb_short"])
        elif cached is not None:
            base.srb_short = cached
        else:
            base.srb_short = self._serve_srb(base, self.screen_suite, "base/srb_short")["score"]
            if not self.resume_state:
                cache_path.parent.mkdir(parents=True, exist_ok=True)
                atomic_write(cache_path, json.dumps(
                    {"model": str(self.base_model), "suite": self.screen_suite,
                     "suite_ids": suite_ids, "bench_version": bench_episodes.BENCH_VERSION,
                     "score": base.srb_short}, sort_keys=True) + "\n")
        self.board.post("loop", "baseline", f"base srb_short={base.srb_short}",
                        {"candidate": base.id, "score": base.srb_short})
        atomic_write(self.run_dir / "curve.jsonl",
                     json.dumps({"generation": 0, "parent": base.id,
                                 "srb_short": base.srb_short}, sort_keys=True) + "\n")
        parent = base
        plateau = 0
        for g in range(1, self.generations + 1):
            best_child = None
            best_gain = None
            gen_children: list[Candidate] = []
            for p in range(profiles.CAPABILITY_DEFAULTS["proposals_per_generation"]):
                child = self._propose(parent, g, p)
                self.candidates.append(child)
                gen_children.append(child)
                if not has_real_edits(child):
                    child.srb_short = parent.srb_short
                    _events(self.root, "SelfRewriteEvaluated",
                            {"candidate": child.id, "parent": parent.id,
                             "srb_short": child.srb_short, "gate": child.gate_submitted,
                             "note": "no submitted edit"})
                    continue
                child.srb_short = self._serve_srb(child, self.screen_suite, f"g{g:02d}/p{p}/srb_short")["score"]
                paired = child.gate_paired or {}
                base_rate = float(paired.get("base_rate") or 0.0)
                edit_rate = float(paired.get("edit_rate") or 0.0)
                base_fin = paired.get("base_finished")
                edit_fin = paired.get("edit_finished")
                base_fin = base_rate if base_fin is None else float(base_fin)
                edit_fin = edit_rate if edit_fin is None else float(edit_fin)

                def _utility(acc, fin):
                    # Coding utility: half accuracy, half completion (not cut at the token limit).
                    return 0.5 * acc + 0.5 * fin

                parent_cap = 0.5 * float(parent.srb_short or 0.0) + 0.5 * _utility(base_rate, base_fin) * 100.0
                child_cap = 0.5 * float(child.srb_short or 0.0) + 0.5 * _utility(edit_rate, edit_fin) * 100.0
                child.capability = round(child_cap, 3)
                gain = child_cap - parent_cap
                _events(self.root, "SelfRewriteEvaluated",
                        {"candidate": child.id, "parent": parent.id,
                         "srb_short": child.srb_short, "capability": child.capability,
                         "parent_capability": round(parent_cap, 3),
                         "coding_base": base_rate, "coding_edit": edit_rate,
                         "finished_base": base_fin, "finished_edit": edit_fin,
                         "gate": child.gate_submitted})
                if gain >= self.min_gain and (best_gain is None or gain > best_gain):
                    best_gain, best_child = gain, child
            if best_child is not None:
                if self.hidden_test:
                    best_child.srb_dev = self._serve_srb(best_child, "dev", f"g{g:02d}/accepted/srb_dev")["score"]
                manager = TargetManager(best_child.gguf_path, port=profiles.EDITOR_PORT,
                                        draft_path=self.draft_path)
                try:
                    manager.ensure(edited=False)
                    best_child.coding_guard = eval_coding_guard(manager, limit=self.guard_limit)["accuracy"]
                finally:
                    manager.stop()
                parent_guard = parent.coding_guard
                if parent_guard is None:
                    pmanager = TargetManager(parent.gguf_path, port=profiles.EDITOR_PORT,
                                             draft_path=self.draft_path)
                    try:
                        pmanager.ensure(edited=False)
                        parent_guard = eval_coding_guard(pmanager, limit=self.guard_limit)["accuracy"]
                    finally:
                        pmanager.stop()
                    parent.coding_guard = parent_guard
                if best_child.coding_guard < parent_guard - 0.10:
                    _events(self.root, "SelfRewriteRejected",
                            {"generation": g, "parent": parent.id,
                             "reason": "coding guard regression",
                             "coding_guard": best_child.coding_guard, "parent_guard": parent_guard})
                    self.board.post("loop", "rejected",
                                    f"gen {g}: {best_child.id} rejected (coding guard "
                                    f"{best_child.coding_guard} < parent {parent_guard})")
                    best_child.accepted = False
                    best_child = None
            if best_child is not None:
                best_child.accepted = True
                _events(self.root, "SelfRewriteAccepted",
                        {"candidate": best_child.id, "parent": parent.id,
                         "srb_short": best_child.srb_short, "srb_dev": best_child.srb_dev,
                         "capability": best_child.capability,
                         "coding_guard": best_child.coding_guard})
                self.board.post("loop", "accepted",
                                f"{best_child.id} accepted: capability_gain={best_gain} "
                                f"srb_short={best_child.srb_short} srb_dev={best_child.srb_dev} "
                                f"coding_guard={best_child.coding_guard}",
                                {"candidate": best_child.id, "parent": parent.id})
                harness_info = {
                    "digest": self.harness_store.digest(),
                    "version": self.harness_store.version(),
                    "path": str(self.harness_store.current_path),
                }
                if best_child.harness_proposals:
                    new_h = self.harness_store.accept(
                        best_child.harness_proposals, loop_id=self.loop_id,
                        candidate_id=best_child.id, weights_digest=best_child.overlay_digest)
                    best_child.harness_digest = new_h["digest"]
                    harness_info = {
                        "digest": new_h["digest"], "version": new_h["version"],
                        "path": new_h.get("snapshot") or str(self.harness_store.current_path),
                    }
                    self.board.post(
                        "loop", "harness-accepted",
                        f"{best_child.id}: committed {len(best_child.harness_proposals)} harness proposal(s); "
                        f"version={new_h['version']} digest={new_h['digest'][:16]}",
                        {"candidate": best_child.id, "harness_version": new_h["version"],
                         "harness_digest": new_h["digest"]})
                if self.life is not None:
                    self.life.adopt(
                        loop_id=self.loop_id, candidate_id=best_child.id,
                        gguf_path=best_child.gguf_path,
                        overlay_digest=best_child.overlay_digest,
                        scores={"generation": g, "srb_short": best_child.srb_short,
                                "srb_dev": best_child.srb_dev,
                                "capability": best_child.capability,
                                "coding_guard": best_child.coding_guard},
                        harness=harness_info)
                parent = best_child
                plateau = 0
            else:
                plateau += 1
                _events(self.root, "SelfRewriteRejected", {"generation": g, "parent": parent.id})
                self.board.post("loop", "rejected",
                                f"gen {g}: no candidate raised capability (min_gain={self.min_gain})",
                                {"generation": g, "parent": parent.id})
            # Every harness proposal not carried by the accepted candidate is declined-before-running.
            for child in gen_children:
                if best_child is not None and child is best_child:
                    continue
                if child.harness_proposals:
                    self.harness_store.decline(
                        child.harness_proposals, loop_id=self.loop_id, candidate_id=child.id,
                        reason="candidate not accepted (gate, capability threshold, or coding guard)")
                    self.board.post(
                        "loop", "harness-declined",
                        f"{child.id}: declined {len(child.harness_proposals)} harness proposal(s) "
                        "before running (candidate not accepted)",
                        {"candidate": child.id,
                         "digests": [p.get("digest") for p in child.harness_proposals]})
            let_go = [
                {
                    "candidate": c.id,
                    "attempted_digest": c.attempted_digest,
                    "gate_reason": c.gate_reason,
                    "gate_accepted": (bool((c.gate_paired or {}).get("accepted"))
                                      if isinstance(c.gate_paired, dict) else None),
                }
                for c in gen_children
                if c is not best_child and c.attempted_digest
                and c.attempted_digest != EMPTY_OVERLAY_DIGEST
            ]
            main_attempt = (best_child.attempted_digest if best_child is not None
                            else (gen_children[0].attempted_digest if gen_children else ""))
            try:
                self.audit.append({
                    "kind": "generation", "loop_id": self.loop_id, "generation": g,
                    "accepted": best_child is not None,
                    "candidate_id": best_child.id if best_child is not None else None,
                    "weight_digest": best_child.overlay_digest if best_child is not None else None,
                    "attempted_digest": main_attempt,
                    "let_go": let_go,
                    "harness_digest": self.harness_store.digest(),
                    "gate_accepted": (bool((best_child.gate_paired or {}).get("accepted"))
                                      if best_child is not None else None),
                })
            except OSError:
                pass
            with open(self.run_dir / "curve.jsonl", "a", encoding="utf-8") as fh:
                fh.write(json.dumps({"generation": g, "parent": parent.id,
                                     "srb_short": parent.srb_short,
                                     "capability": parent.capability,
                                     "accepted": best_child is not None}, sort_keys=True) + "\n")
            atomic_write(self.run_dir / "archive.jsonl",
                         "\n".join(json.dumps(asdict(c), sort_keys=True) for c in self.candidates) + "\n")
            if plateau >= profiles.CAPABILITY_DEFAULTS["plateau_patience"]:
                break
        # Hidden-test report on final accepted candidate (never used for selection)
        if self.hidden_test:
            parent.srb_test = self._serve_srb(parent, "test", "final/srb_test")["score"]
        summary = {"loop_id": self.loop_id, "generations_run": len(self.candidates) - 1,
                   "best": asdict(parent), "wall_seconds": round(time.time() - started, 1),
                   "candidates": len(self.candidates)}
        atomic_write(self.run_dir / "summary.json", json.dumps(summary, indent=2, sort_keys=True) + "\n")
        return summary
