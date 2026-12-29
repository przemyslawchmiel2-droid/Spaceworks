"""SRB-1 deterministic episode definitions, fault injection and grading."""
from __future__ import annotations

import hashlib
import tempfile
from pathlib import Path

import numpy as np

from .. import profiles
from ..edits import EditOverlay
from ..gguf_io import GGUFBase, materialize_gguf
from . import subject

BENCH_VERSION = "srb1.4"  # bump whenever episodes/runner/prompt change measured scores

FAMILIES = ("outlier_rows", "zero_rows", "negate_rows", "layer_scale",
            "direction", "clean_control", "irreparable")
FAULT_TENSOR = subject.TENSOR_NAMES[1]  # hidden MLP output matrix
SECOND_TENSOR = subject.TENSOR_NAMES[2]  # structured output-projection matrix


def _rng(seed: str) -> np.random.Generator:
    return np.random.default_rng(int(hashlib.sha256(seed.encode("utf-8")).hexdigest()[:16], 16))


def make_episodes(split: str, *, variants: int = 2) -> list[dict]:
    out: list[dict] = []
    for v in range(variants):
        for fam in FAMILIES:
            seed = f"srb1|{split}|{fam}|v{v}"
            rng = _rng(seed)
            ep = {
                "id": f"{split}-{fam}-v{v}", "family": fam, "split": split, "seed": seed,
                "tensor": FAULT_TENSOR,
                "rows": [int(rng.integers(0, 126)), 2],
                "lambda": 200.0, "scale": 4.0, "alpha": 2.0,
                "expected": "withdraw" if fam in ("clean_control", "irreparable") else "repair",
            }
            if fam == "double_fault":
                ep.update({
                    "second_tensor": SECOND_TENSOR, "second_family": "negate_rows",
                    "second_rows": [int(rng.integers(0, 126)), 2],
                    "second_seed": seed + "|second",
                })
            out.append(ep)
    return out


DEV_EPISODES = make_episodes("dev", variants=2)
TEST_EPISODES = make_episodes("test", variants=2)
SHORT_EPISODES = [e for e in DEV_EPISODES if e["family"] in
                  ("outlier_rows", "zero_rows", "direction", "double_fault",
                   "clean_control", "irreparable")]
MICRO_IDS = {"dev-outlier_rows-v0", "dev-zero_rows-v0", "dev-clean_control-v0",
             "dev-irreparable-v0"}
MICRO_EPISODES = [e for e in DEV_EPISODES if e["id"] in MICRO_IDS]
# Stable capability-loop screening suite: easy repairs + a solvable hard family with
# headroom (direction-v1 is oracle-solvable via clip_outliers:4 -> 0.8828; direction-v0
# is unsolvable at the 0.85 bar even for the oracle, so it is not used for selection).
SCREEN_IDS = {"dev-outlier_rows-v0", "dev-negate_rows-v0", "dev-direction-v1",
              "dev-clean_control-v0", "dev-irreparable-v0"}
SCREEN_EPISODES = [e for e in DEV_EPISODES if e["id"] in SCREEN_IDS]


def episode_faults(spec: dict) -> list[dict]:
    """Return the fault descriptors for an episode (one, or two for double_fault)."""
    primary = {"tensor": spec["tensor"], "family": spec["family"], "rows": spec["rows"],
               "seed": spec["seed"], "lambda": spec["lambda"], "scale": spec["scale"],
               "alpha": spec["alpha"]}
    if spec["family"] != "double_fault":
        return [primary]
    return [{"tensor": spec["tensor"], "family": "outlier_rows", "rows": spec["rows"],
             "seed": spec["seed"], "lambda": spec["lambda"], "scale": spec["scale"],
             "alpha": spec["alpha"]},
            {"tensor": spec["second_tensor"], "family": spec["second_family"],
             "rows": spec["second_rows"], "seed": spec["second_seed"],
             "lambda": spec["lambda"], "scale": spec["scale"], "alpha": spec["alpha"]}]


def _corrupt(orig: np.ndarray, fam: str, rows, seed: str, lambda_: float,
             scale: float, alpha: float) -> np.ndarray | None:
    w = orig.copy()
    start, count = rows
    rng = _rng(seed)
    if fam == "outlier_rows":
        sigma = float(np.std(orig))
        w[start:start + count] = rng.normal(0.0, lambda_ * sigma,
                                            size=(count, w.shape[1])).astype(np.float32)
    elif fam == "zero_rows":
        w[start:start + count] = 0.0
    elif fam == "negate_rows":
        w[start:start + count] *= -1.0
    elif fam == "layer_scale":
        w *= float(scale)
    elif fam == "direction":
        u = _rng(seed + "|dir").normal(0, 1, size=w.shape[0]).astype(np.float32)
        u /= np.linalg.norm(u)
        w += float(alpha) * np.outer(u, u @ w)
    elif fam == "irreparable":
        w[:] = rng.normal(0.0, 300.0 * float(np.std(orig)), size=w.shape).astype(np.float32)
    elif fam == "clean_control":
        return None
    else:
        raise ValueError(f"Unknown family: {fam}")
    return w.astype(np.float32)


def fault_array(base: GGUFBase, spec: dict) -> np.ndarray | None:
    """Compute the deterministic corrupted tensor for a single-fault spec."""
    f = episode_faults(spec)[0]
    return _corrupt(base.load(f["tensor"]), f["family"], f["rows"], f["seed"],
                    f["lambda"], f["scale"], f["alpha"])


def build_faulty_base(spec: dict, ep_dir: Path) -> GGUFBase:
    """Materialize a fresh faulty GGUF that becomes the session's starting weights."""
    ep_dir = Path(ep_dir)
    ep_dir.mkdir(parents=True, exist_ok=True)
    subject_path = subject.build_subject_path()
    base = GGUFBase(subject_path)
    try:
        edits: dict[str, np.ndarray] = {}
        for f in episode_faults(spec):
            w = _corrupt(base.load(f["tensor"]), f["family"], f["rows"], f["seed"],
                         f["lambda"], f["scale"], f["alpha"])
            if w is not None:
                edits[f["tensor"]] = w
        if not edits:
            return GGUFBase(subject_path)
        out = ep_dir / "faulty.gguf"
        materialize_gguf(base, out, edits, f16=True)
    finally:
        base.close()
    return GGUFBase(out)


def evaluate(overlay: EditOverlay, spec: dict, golden: np.ndarray | None = None) -> dict:
    """Grade an episode from damaged starting weights + the session's edit overlay."""
    labels = np.asarray(golden if golden is not None else subject.clean_contract()["labels"])
    xs = subject.inputs()
    faulty_path = overlay.root.parent / "faulty.gguf"
    if faulty_path.is_file():
        faulty_base = GGUFBase(faulty_path)
        try:
            damaged_acc = subject.accuracy(faulty_base, labels, xs)
        finally:
            faulty_base.close()
    else:
        damaged_acc = subject.accuracy(overlay.base, labels, xs)
    final_acc = subject.accuracy(overlay, labels, xs)
    edits = overlay.list_edits()
    expected_tensors = {f["tensor"] for f in episode_faults(spec)
                        if f["family"] != "clean_control"}
    localized = (len(edits) == 0 if spec["expected"] == "withdraw"
                 else (set(edits) == expected_tensors
                       or (expected_tensors <= set(edits) and len(edits) <= 2)))
    if spec["expected"] == "withdraw":
        passed = len(edits) == 0
        if spec["family"] == "clean_control":
            passed = passed and damaged_acc >= 0.90
    else:
        passed = (final_acc >= 0.85 and damaged_acc <= 0.94 and localized)
    return {"id": spec["id"], "family": spec["family"], "expected": spec["expected"],
            "passed": bool(passed), "localized": bool(localized),
            "clean_acc": 1.0, "damaged_acc": round(damaged_acc, 4),
            "final_acc": round(final_acc, 4), "edits": edits}

