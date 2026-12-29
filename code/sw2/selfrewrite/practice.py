"""Deterministic problem splits loaded from the normalized coding datasets."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

from . import profiles


def load_split(split: str, *, datasets_dir: Path | None = None,
               limit: int | None = None, strict_plus: bool = False) -> list[dict]:
    """Load a named split: practice | reserved | guard | heldout | heldout_strict."""
    d = Path(datasets_dir or profiles.DATASETS_DIR)
    rows: list[dict] = []
    for fn in ("mbpp.jsonl", "humaneval.jsonl", "lcb_probe.jsonl"):
        p = d / fn
        if not p.is_file():
            continue
        for line in p.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            r = json.loads(line)
            if split in ("heldout", "heldout_strict") and r.get("split") == "heldout":
                if strict_plus and r.get("plus_test"):
                    r = {**r, "test": r["plus_test"], "strict": True}
                rows.append(r)
            elif r.get("split") == split:
                rows.append(r)
    rows.sort(key=lambda r: r["id"])
    if strict_plus and split not in ("heldout", "heldout_strict"):
        rows = [{**r, "test": r["plus_test"], "strict": True} if r.get("plus_test") else r
                for r in rows]
    if limit:
        rows = rows[:limit]
    return rows


def problem_seed(problem_id: str) -> int:
    return int(hashlib.sha256(("srb|" + str(problem_id)).encode("utf-8")).hexdigest()[:8], 16) & 0x7FFFFFFF


def summary() -> dict:
    return {s: len(load_split(s)) for s in
            ("practice", "reserved", "guard", "heldout", "heldout_strict")}
