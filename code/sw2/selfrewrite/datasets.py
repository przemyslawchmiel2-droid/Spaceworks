r"""Download and normalize deterministic coding benchmarks onto G:\ddd."""
from __future__ import annotations

import gzip
import hashlib
import io
import json
import random
import urllib.request
from pathlib import Path

from . import profiles

SOURCES = {
    "humaneval": "https://raw.githubusercontent.com/openai/human-eval/master/data/HumanEval.jsonl.gz",
    "humaneval_plus": "https://huggingface.co/datasets/evalplus/humanevalplus/resolve/main/test.jsonl",
    "mbpp_full": "https://raw.githubusercontent.com/google-research/google-research/master/mbpp/mbpp.jsonl",
    "mbpp_sanitized": "https://raw.githubusercontent.com/google-research/google-research/master/mbpp/sanitized-mbpp.json",
    "lcb_v6": "https://huggingface.co/datasets/livecodebench/code_generation_lite/resolve/main/test6.jsonl",
}
HF_ROWS_API = "https://datasets-server.huggingface.co/rows"


def _fetch(url: str, timeout: int = 60) -> bytes:
    req = urllib.request.Request(url, headers={"User-Agent": "spaceworks-selfrewrite/1.0"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return resp.read()


def _jsonl(text: str) -> list[dict]:
    return [json.loads(line) for line in text.splitlines() if line.strip()]


def _write_jsonl(path: Path, rows: list[dict]) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = "\n".join(json.dumps(r, sort_keys=True, ensure_ascii=False) for r in rows) + "\n"
    path.write_text(payload, encoding="utf-8")
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _hf_rows(dataset: str, config: str, split: str, max_rows: int = 500) -> list[dict]:
    out: list[dict] = []
    for offset in range(0, max_rows, 100):
        url = f"{HF_ROWS_API}?dataset={dataset}&config={config}&split={split}&offset={offset}&length=100"
        try:
            data = json.loads(_fetch(url, timeout=45).decode("utf-8"))
        except Exception:
            break
        rows = [r["row"] for r in data.get("rows", [])]
        out.extend(rows)
        if len(rows) < 100:
            break
    return out


def _lcb_slice(max_problems: int = 60) -> list[dict]:
    req = urllib.request.Request(SOURCES["lcb_v6"], headers={"User-Agent": "spaceworks-selfrewrite/1.0"})
    out: list[dict] = []
    with urllib.request.urlopen(req, timeout=120) as resp:
        for raw in resp:
            line = raw.decode("utf-8", errors="replace").strip()
            if not line:
                continue
            try:
                row = json.loads(line)
            except ValueError:
                continue
            io_spec = row.get("input_output") or {}
            if isinstance(io_spec, dict):
                io_spec = {"inputs": (io_spec.get("inputs") or [])[:2],
                           "outputs": (io_spec.get("outputs") or [])[:2],
                           "fn_name": io_spec.get("fn_name")}
            out.append({
                "id": "LCB/" + str(row.get("question_id") or len(out)),
                "kind": "lcb", "source": "livecodebench_v6",
                "prompt": row.get("question_content") or "",
                "starter_code": row.get("starter_code") or "",
                "difficulty": row.get("difficulty") or "",
                "input_output": io_spec,
                "split": "heldout",
            })
            if len(out) >= max_problems:
                break
    return out


def download_all(out_dir: Path | None = None, *, include_lcb: bool = True) -> dict:
    """Download, normalize and split the coding benchmark bundle."""
    profiles.ensure_dirs()
    out_dir = Path(out_dir or profiles.DATASETS_DIR)
    out_dir.mkdir(parents=True, exist_ok=True)
    manifest: dict = {"sources": SOURCES, "files": {}, "counts": {}}

    # HumanEval + HumanEval+ extended tests
    he_raw = _jsonl(gzip.decompress(_fetch(SOURCES["humaneval"])).decode("utf-8"))
    hep_rows = _jsonl(_fetch(SOURCES["humaneval_plus"]).decode("utf-8"))
    hep_map = {str(r.get("task_id")): r for r in hep_rows}
    humaneval = []
    for r in he_raw:
        tid = str(r["task_id"])
        plus = hep_map.get(tid) or {}
        humaneval.append({
            "id": tid, "kind": "humaneval", "source": "humaneval",
            "prompt": r["prompt"], "entry_point": r["entry_point"],
            "test": r["test"], "plus_test": plus.get("test") or "",
            "canonical_solution": r.get("canonical_solution", ""), "split": "heldout",
        })
    manifest["files"]["humaneval.jsonl"] = _write_jsonl(out_dir / "humaneval.jsonl", humaneval)
    manifest["counts"]["humaneval"] = len(humaneval)

    # MBPP sanitized + full, deduplicated, with deterministic splits
    mbpp_s = json.loads(_fetch(SOURCES["mbpp_sanitized"]).decode("utf-8"))
    mbpp_f = _jsonl(_fetch(SOURCES["mbpp_full"]).decode("utf-8"))
    mbpp_plus = {str(r.get("task_id")): r for r in _hf_rows("evalplus/mbppplus", "default", "test")}
    by_id: dict[int, dict] = {}
    for r in mbpp_f:
        tid = int(r["task_id"])
        by_id[tid] = {"id": f"MBPP/{tid}", "kind": "mbpp", "source": "mbpp_full",
                      "text": r.get("text", ""), "code": r.get("code", ""),
                      "test_list": r.get("test_list") or [], "test_imports": [],
                      "test_setup_code": r.get("test_setup_code") or "",
                      "plus_test": "", "split": "reserved"}
    for r in mbpp_s:
        tid = int(r["task_id"])
        rec = by_id.setdefault(tid, {"id": f"MBPP/{tid}", "kind": "mbpp", "source": "mbpp_sanitized",
                                     "text": r.get("text", ""), "code": r.get("code", ""),
                                     "test_list": [], "test_imports": [], "test_setup_code": ""})
        rec["source"] = "mbpp_sanitized"
        rec["text"] = r.get("text", rec["text"])
        rec["test_list"] = r.get("test_list") or rec["test_list"]
        rec["test_imports"] = r.get("test_imports") or []
    mbpp = sorted(by_id.values(), key=lambda x: int(x["id"].split("/")[1]))
    ids = [r["id"] for r in mbpp]
    rng = random.Random(42)
    rng.shuffle(ids)
    reserved = set(ids[:128])
    guard = set(ids[128:274])
    for r in mbpp:
        r["split"] = "reserved" if r["id"] in reserved else ("guard" if r["id"] in guard else "practice")
        pr = mbpp_plus.get(r["id"].split("/")[1])
        if pr:
            r["plus_test"] = pr.get("test") or ""
    manifest["files"]["mbpp.jsonl"] = _write_jsonl(out_dir / "mbpp.jsonl", mbpp)
    manifest["counts"]["mbpp"] = len(mbpp)
    manifest["counts"]["mbpp_splits"] = {s: sum(1 for r in mbpp if r["split"] == s)
                                         for s in ("practice", "reserved", "guard")}

    if include_lcb:
        lcb = _lcb_slice()
        manifest["files"]["lcb_probe.jsonl"] = _write_jsonl(out_dir / "lcb_probe.jsonl", lcb)
        manifest["counts"]["lcb_probe"] = len(lcb)

    (out_dir / "manifest.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return manifest


if __name__ == "__main__":
    print(json.dumps(download_all(), indent=2))
