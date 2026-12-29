r"""Transparent append-only local peer board for self-rewrite sessions.

Sessions, the capability loop and reviewers post short notes (hypotheses,
candidate edits, scores) so later generations can read them. Local JSONL only;
every entry carries a content hash and the loop records board digests.
"""
from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path

from . import profiles


class PeerBoard:
    def __init__(self, path: Path | str | None = None):
        self.path = Path(path or (profiles.STATE_DIR / "board" / "board.jsonl"))
        self.path.parent.mkdir(parents=True, exist_ok=True)

    def post(self, sender: str, kind: str, text: str, meta: dict | None = None) -> dict:
        row = {
            "ts": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "sender": str(sender)[:80], "kind": str(kind)[:40],
            "text": str(text)[:4000], "meta": meta or {},
        }
        row["id"] = hashlib.sha256(
            json.dumps(row, sort_keys=True, ensure_ascii=False).encode("utf-8")).hexdigest()[:16]
        with self.path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(row, sort_keys=True, ensure_ascii=False) + "\n")
        return row

    def read(self, limit: int = 20) -> list[dict]:
        if not self.path.is_file():
            return []
        rows = []
        for line in self.path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                try:
                    rows.append(json.loads(line))
                except ValueError:
                    continue
        return rows[-max(1, limit):]

    def render(self, limit: int = 8) -> str:
        rows = self.read(limit)
        return "\n".join(f"[{r['sender']}/{r['kind']}] {r['text'][:600]}" for r in rows)

    def digest(self) -> str:
        if not self.path.is_file():
            return ""
        return hashlib.sha256(self.path.read_bytes()).hexdigest()
