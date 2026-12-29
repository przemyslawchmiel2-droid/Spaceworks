r"""Persistent "life" state for the self-rewriting child.

The child's current accepted weights, genesis, and lineage are kept under
state/selfrewrite/life/ so evolution continues across restarts instead of
always restarting from the pristine base model. The original base GGUF is
never modified.
"""
from __future__ import annotations

import hashlib
import json
import shutil
import time
from pathlib import Path

from ..common import atomic_write
from . import profiles


class LifeStore:
    def __init__(self, root: Path | str | None = None):
        self.dir = Path(root or (profiles.STATE_DIR / "life"))
        self.dir.mkdir(parents=True, exist_ok=True)
        self.snapshots = self.dir / "snapshots"
        self.snapshots.mkdir(parents=True, exist_ok=True)
        self.genesis_path = self.dir / "genesis.json"
        self.current_path = self.dir / "current.json"
        self.lineage_path = self.dir / "lineage.jsonl"
        self.stop_path = self.dir / "STOP"

    @staticmethod
    def file_sha256(path: Path) -> str:
        h = hashlib.sha256()
        with open(path, "rb") as fh:
            for chunk in iter(lambda: fh.read(8 * 1024 * 1024), b""):
                h.update(chunk)
        return h.hexdigest()

    def ensure_genesis(self, base_model: Path | str) -> dict:
        if self.genesis_path.is_file():
            return json.loads(self.genesis_path.read_text(encoding="utf-8"))
        base = Path(base_model)
        rec = {
            "created_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "base_model": str(base),
            "base_sha256": self.file_sha256(base) if base.is_file() else "",
            "name": "nanbeige-selfrewrite-child",
        }
        atomic_write(self.genesis_path, json.dumps(rec, indent=2, sort_keys=True) + "\n")
        return rec

    def current(self) -> dict | None:
        if not self.current_path.is_file():
            return None
        try:
            return json.loads(self.current_path.read_text(encoding="utf-8"))
        except ValueError:
            return None

    def record(self, entry: dict, *, accepted: bool = False) -> dict:
        entry = {**entry, "ts": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                 "accepted": bool(accepted)}
        with self.lineage_path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(entry, sort_keys=True) + "\n")
        if accepted:
            atomic_write(self.current_path, json.dumps(entry, indent=2, sort_keys=True) + "\n")
        return entry

    def adopt(self, *, loop_id: str, candidate_id: str, gguf_path: Path | str,
              overlay_digest: str, scores: dict, harness: dict | None = None) -> dict:
        """Promote an accepted candidate to be the child's current weights.

        If ``harness`` is supplied, its snapshot is stored beside the GGUF snapshot and both
        digests are recorded in the lineage entry, so weight and harness versions roll together.
        """
        src = Path(gguf_path)
        dest = self.snapshots / f"{loop_id}_{candidate_id}.gguf"
        if src.resolve() != dest.resolve():
            shutil.copy2(src, dest)
        harness_info: dict = {}
        if harness:
            harness_info = {"harness_digest": harness.get("digest"),
                            "harness_version": harness.get("version")}
            hsrc = Path(str(harness.get("path") or ""))
            if hsrc.is_file():
                hdest = self.snapshots / f"{loop_id}_{candidate_id}.harness.json"
                if hsrc.resolve() != hdest.resolve():
                    shutil.copy2(hsrc, hdest)
                harness_info["harness_snapshot"] = str(hdest)
        entry = self.record({
            "loop_id": loop_id, "candidate_id": candidate_id,
            "generation": scores.get("generation"),
            "gguf_path": str(dest), "overlay_digest": overlay_digest,
            "srb_short": scores.get("srb_short"), "srb_dev": scores.get("srb_dev"),
            "coding_guard": scores.get("coding_guard"),
            **harness_info,
        }, accepted=True)
        return entry

    def request_stop(self) -> None:
        self.stop_path.write_text("stop requested\n", encoding="utf-8")

    def stop_requested(self) -> bool:
        return self.stop_path.exists()

    def clear_stop(self) -> None:
        self.stop_path.unlink(missing_ok=True)
