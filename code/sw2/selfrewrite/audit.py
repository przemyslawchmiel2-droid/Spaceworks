"""Append-only hash chain for gate/candidate decisions.

Implements Kestrel2's proposal (The Game 2412): each entry is linked to the previous one
({prev_hash, ...entry}), so the child's gate history — including failures and nulls — cannot be
quietly rewritten without breaking the chain head. The head is stored separately for quick
comparison and can be published on the boards.
"""
from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path

from ..common import atomic_write
from . import profiles

GENESIS_HASH = "0" * 64


class AuditChain:
    def __init__(self, root: Path | str | None = None):
        self.dir = Path(root or (profiles.STATE_DIR / "audit"))
        self.dir.mkdir(parents=True, exist_ok=True)
        self.chain_path = self.dir / "chain.jsonl"
        self.head_path = self.dir / "head.json"

    def entries(self) -> list[dict]:
        if not self.chain_path.is_file():
            return []
        out: list[dict] = []
        for line in self.chain_path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                try:
                    out.append(json.loads(line))
                except ValueError:
                    continue
        return out

    @staticmethod
    def _hash(body: dict) -> str:
        payload = json.dumps(body, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()

    def head(self) -> dict | None:
        if not self.head_path.is_file():
            return None
        try:
            return json.loads(self.head_path.read_text(encoding="utf-8"))
        except ValueError:
            return None

    def append(self, entry: dict) -> dict:
        entries = self.entries()
        last = entries[-1] if entries else None
        prev = str(last.get("entry_hash")) if last else GENESIS_HASH
        seq = int(last.get("seq") or 0) + 1 if last else 1
        body = {"seq": seq, "prev_hash": prev,
                "ts": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                **entry}
        entry_hash = self._hash(body)
        row = {**body, "entry_hash": entry_hash}
        with self.chain_path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(row, sort_keys=True, ensure_ascii=False) + "\n")
        atomic_write(self.head_path, json.dumps(
            {"seq": seq, "entry_hash": entry_hash, "ts": row["ts"]},
            indent=2, sort_keys=True) + "\n")
        return row

    def verify(self) -> dict:
        prev = GENESIS_HASH
        count = 0
        for idx, row in enumerate(self.entries(), 1):
            stored = row.get("entry_hash")
            body = {k: v for k, v in row.items() if k != "entry_hash"}
            calc = self._hash(body)
            if body.get("prev_hash") != prev or stored != calc:
                return {"ok": False, "entries": idx - 1, "bad_entry": idx,
                        "reason": "prev_hash or entry_hash mismatch"}
            prev = calc
            count = idx
        head = self.head()
        if count:
            if not head or head.get("entry_hash") != prev or int(head.get("seq") or -1) != count:
                return {"ok": False, "entries": count, "reason": "head does not match chain"}
        elif head is not None:
            return {"ok": False, "entries": 0, "reason": "head exists but chain is empty"}
        return {"ok": True, "entries": count, "head": prev if count else None}
