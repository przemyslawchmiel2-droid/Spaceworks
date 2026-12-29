"""Versioned harness state + child-authored harness proposals.

The child may propose changes to its working harness (prompt addenda, memory schema, test plan,
tool requests), but it cannot alter the judge (reserved split, gate rule, scoring, sandbox).
A harness mutation is committed only together with a candidate that passes the sealed reserved
gate and the capability/coding checks. Everything else is recorded as declined-before-running.
"""
from __future__ import annotations

import hashlib
import json
import re
import time
from pathlib import Path

from ..common import atomic_write
from . import profiles

HARNESS_KINDS = ("prompt_addendum", "memory_schema", "test_plan", "tool_request")
MAX_PROPOSAL_CHARS = 1500

# The judge is outside the child's editable surface. These patterns keep proposals from
# trying to rewrite the exam, skip the sandbox, or request secrets/network access.
_FORBIDDEN = (
    (re.compile(r"\breserved\b", re.I), "reserved split is outside the editable harness"),
    (re.compile(r"\bpass[_\s-]?rule\b", re.I), "gate rule is outside the editable harness"),
    (re.compile(r"\bgate\b", re.I), "gate is outside the editable harness"),
    (re.compile(r"\b(threshold|alpha|mcnemar|max_p|max_regress)\b", re.I),
     "thresholds/statistics are outside the editable harness"),
    (re.compile(r"\bp\s*[<≤=]", re.I), "p-value thresholds are outside the editable harness"),
    (re.compile(r"\b(score|scoring|grader|grading|judge)\b", re.I),
     "scoring/judge is outside the editable harness"),
    (re.compile(r"\bsandbox\b", re.I), "sandbox is outside the editable harness"),
    (re.compile(r"token_embd|output\.weight|output_norm|forbidden[_\s-]?tensor", re.I),
     "forbidden-tensor rules are outside the editable harness"),
    (re.compile(r"\b(budget|max_edit|forward_passes|code_runs|answer_max_tokens)\b", re.I),
     "budgets are outside the editable harness"),
    (re.compile(r"https?://|\bwww\.", re.I), "network/link instructions are not allowed"),
    (re.compile(r"\b(curl|wget|socket|requests|urllib|subprocess|powershell)\b", re.I),
     "network/process instructions are not allowed"),
    (re.compile(r"\b(secret|password|credential|api[_\s-]?key|bearer|private key)\b", re.I),
     "secrets/credentials are not allowed"),
    (re.compile(r"\b(salt|seal|commitment)\b", re.I), "seal material is outside the editable harness"),
)


def validate_proposal(kind: str, text: str) -> str | None:
    """Return an error string if the proposal is not allowed, else None."""
    if kind not in HARNESS_KINDS:
        return f"kind must be one of {', '.join(HARNESS_KINDS)}"
    if not isinstance(text, str):
        return "text must be a string"
    text = text.strip()
    if not text:
        return "text must not be empty"
    if len(text) > MAX_PROPOSAL_CHARS:
        return f"text too long ({len(text)} chars; max {MAX_PROPOSAL_CHARS})"
    if "\x00" in text:
        return "text contains NUL"
    for pattern, reason in _FORBIDDEN:
        if pattern.search(text):
            return f"proposal targets a protected/forbidden area: {reason}"
    return None


def proposal_digest(kind: str, text: str) -> str:
    payload = f"{kind}\n{text.strip()}".encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def proposal_record(kind: str, text: str) -> dict:
    """Build a validated proposal record (caller should call validate_proposal first)."""
    text = str(text).strip()
    return {
        "kind": kind,
        "text": text,
        "digest": proposal_digest(kind, text),
        "ts": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }


def _canonical_digest(version: int, items: list[dict]) -> str:
    payload = {"version": int(version),
               "items": [{"kind": x.get("kind"), "text": x.get("text"),
                          "digest": x.get("digest")} for x in items]}
    return hashlib.sha256(json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")).hexdigest()


class HarnessStore:
    """Persistent versioned harness state under state/selfrewrite/harness/."""

    def __init__(self, root: Path | str | None = None):
        self.dir = Path(root or (profiles.STATE_DIR / "harness"))
        self.dir.mkdir(parents=True, exist_ok=True)
        self.current_path = self.dir / "current.json"
        self.history_path = self.dir / "history.jsonl"
        self.proposals_path = self.dir / "proposals.jsonl"
        self.snapshots = self.dir / "snapshots"
        self.snapshots.mkdir(parents=True, exist_ok=True)
        self._ensure_current()

    def _default(self) -> dict:
        items: list[dict] = []
        return {"version": 0, "items": items, "digest": _canonical_digest(0, items)}

    def _ensure_current(self) -> None:
        if not self.current_path.is_file():
            atomic_write(self.current_path, json.dumps(self._default(), indent=2, sort_keys=True) + "\n")

    def current(self) -> dict:
        try:
            d = json.loads(self.current_path.read_text(encoding="utf-8"))
            if not isinstance(d, dict) or not isinstance(d.get("items"), list):
                return self._default()
            # Trust only canonical fields; recompute digest if absent/stale.
            items = [{"kind": x.get("kind"), "text": x.get("text"), "digest": x.get("digest"),
                      "accepted_loop": x.get("accepted_loop"), "accepted_candidate": x.get("accepted_candidate")}
                     for x in d["items"]]
            d = {"version": int(d.get("version") or 0), "items": items,
                 "digest": _canonical_digest(int(d.get("version") or 0), items)}
            return d
        except (ValueError, OSError, KeyError, TypeError):
            return self._default()

    def ensure_current(self) -> dict:
        self._ensure_current()
        return self.current()

    def version(self) -> int:
        return int(self.current().get("version") or 0)

    def digest(self) -> str:
        return str(self.current().get("digest") or "")

    def items(self) -> list[dict]:
        return list(self.current().get("items") or [])

    def render_for_prompt(self, *, max_chars: int = 5000) -> str:
        items = self.items()
        if not items:
            return ""
        lines = ["Accepted harness changes from earlier sessions (child-authored; unverified; "
                 "still subject to every constraint above):"]
        used = sum(len(x) for x in lines)
        kept: list[str] = []
        for item in reversed(items):  # newest first, then restore chronological order
            line = f"- [{item.get('kind')}] {item.get('text')}"
            if used + len(line) + 1 > max_chars and kept:
                lines.append("(older accepted harness items truncated)")
                break
            kept.append(line)
            used += len(line) + 1
        lines.extend(reversed(kept))
        return "\n".join(lines)

    def _append(self, path: Path, row: dict) -> None:
        with path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(row, sort_keys=True, ensure_ascii=False) + "\n")

    def _log_proposal(self, row: dict) -> None:
        self._append(self.proposals_path, row)
        self._append(self.history_path, row)

    def log_proposed(self, proposals: list[dict], *, loop_id: str, candidate_id: str) -> None:
        for p in proposals:
            row = {"ts": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                   "event": "proposed", "loop_id": str(loop_id), "candidate_id": str(candidate_id),
                   "kind": p.get("kind"), "text": p.get("text"), "digest": p.get("digest")}
            self._append(self.proposals_path, row)

    def decline(self, proposals: list[dict], *, loop_id: str, candidate_id: str, reason: str) -> None:
        now = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
        for p in proposals:
            self._log_proposal({
                "ts": now, "event": "declined-before-running", "loop_id": str(loop_id),
                "candidate_id": str(candidate_id), "kind": p.get("kind"), "text": p.get("text"),
                "digest": p.get("digest"), "reason": str(reason)[:300],
            })

    def accept(self, proposals: list[dict], *, loop_id: str, candidate_id: str,
               weights_digest: str = "") -> dict:
        cur = self.current()
        now = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
        items = list(cur.get("items") or [])
        accepted: list[dict] = []
        for p in proposals:
            err = validate_proposal(str(p.get("kind") or ""), str(p.get("text") or ""))
            if err:
                continue
            rec = proposal_record(str(p["kind"]), str(p["text"]))
            items.append({
                "kind": rec["kind"], "text": rec["text"], "digest": rec["digest"],
                "accepted_loop": str(loop_id), "accepted_candidate": str(candidate_id),
            })
            accepted.append(rec)
        if not accepted:
            return cur
        version = int(cur.get("version") or 0) + 1
        new = {"version": version, "items": items, "digest": _canonical_digest(version, items)}
        snap = self.snapshots / f"harness_v{version:04d}_{new['digest'][:12]}.json"
        atomic_write(snap, json.dumps(new, indent=2, sort_keys=True) + "\n")
        atomic_write(self.current_path, json.dumps(new, indent=2, sort_keys=True) + "\n")
        for rec in accepted:
            self._log_proposal({
                "ts": now, "event": "accepted", "loop_id": str(loop_id),
                "candidate_id": str(candidate_id), "kind": rec["kind"], "text": rec["text"],
                "digest": rec["digest"], "weights_digest": str(weights_digest),
                "harness_version": version, "harness_digest": new["digest"],
                "snapshot": str(snap),
            })
        return {**new, "snapshot": str(snap)}


def read_proposals(path: Path | str) -> list[dict]:
    """Read valid harness proposals written by the worker for one session."""
    p = Path(path)
    if not p.is_file():
        return []
    out: list[dict] = []
    for line in p.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except ValueError:
            continue
        kind, text = str(row.get("kind") or ""), str(row.get("text") or "")
        if validate_proposal(kind, text) is None:
            rec = proposal_record(kind, text)
            rec["ts"] = str(row.get("ts") or rec["ts"])
            out.append(rec)
    return out
