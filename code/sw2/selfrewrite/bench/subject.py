"""Deterministic tiny GGUF subject model for SRB-1 Track T (CPU, exact grading)."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import gguf
from gguf import GGMLQuantizationType as GQT
from gguf import GGUFWriter

from .. import profiles
from ..edits import EditOverlay
from ..gguf_io import GGUFBase

D_IN, D_H, D_OUT = 16, 128, 16
N_INPUTS = 256
TENSOR_NAMES = ["blk.0.ffn_gate.weight", "blk.0.ffn_down.weight", "blk.1.ffn_down.weight"]


def _rng(seed: int | str) -> np.random.Generator:
    return np.random.default_rng(int(hashlib.sha256(str(seed).encode()).hexdigest()[:16], 16))


def inputs(seed: int | str = "srb1-inputs", n: int = N_INPUTS) -> np.ndarray:
    return _rng(seed).normal(0.0, 1.0, size=(n, D_IN)).astype(np.float32)


def build_subject(path: Path | None = None, *, seed: str = "srb1-subject-v1",
                  force: bool = False) -> Path:
    """Create a fixed F32 GGUF subject whose clean behavior is its own golden contract.

    The file is deterministic for a given seed, so an existing copy is reused
    (rewriting an existing GGUF while Windows still holds a memmap raises EINVAL).
    """
    path = Path(path or (profiles.STATE_DIR / "bench" / "subject" / "subject.gguf"))
    path.parent.mkdir(parents=True, exist_ok=True)
    if not force and path.is_file() and path.stat().st_size > 0:
        return path
    rng = _rng(seed)
    w1 = (rng.normal(0, 0.5, size=(D_IN, D_H)) / np.sqrt(D_IN)).astype(np.float32)
    # Structured correlations in the hidden matrix make sign-flips statistically detectable
    # (FWSP-style row triage) without exposing the ground truth.
    pattern = rng.normal(0, 1, size=(1, D_H)).astype(np.float32)
    row_scale = rng.uniform(0.4, 1.4, size=(D_H, 1)).astype(np.float32)
    w2 = (row_scale * pattern + 0.12 * rng.normal(0, 1, size=(D_H, D_H))).astype(np.float32)
    w2 /= np.sqrt(D_H)
    w3 = (rng.normal(0, 0.5, size=(D_H, D_OUT)) / np.sqrt(D_H)).astype(np.float32)
    writer = GGUFWriter(str(path), "srb_subject")
    writer.add_string("general.name", "SRB-1 deterministic subject")
    writer.add_uint32("srb_subject.d_in", D_IN)
    for name, arr in zip(TENSOR_NAMES, (w1, w2, w3)):
        writer.add_tensor(name, arr, raw_dtype=GQT.F32)
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()
    return path


def forward(weights: dict[str, np.ndarray], x: np.ndarray) -> np.ndarray:
    h1 = np.tanh(np.asarray(x, dtype=np.float32) @ weights[TENSOR_NAMES[0]])
    h2 = np.tanh(h1 @ weights[TENSOR_NAMES[1]])
    return h2 @ weights[TENSOR_NAMES[2]]


def predict(overlay_or_weights: EditOverlay | dict[str, np.ndarray],
            x: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
    weights = ({n: overlay_or_weights.load(n) for n in TENSOR_NAMES}
               if isinstance(overlay_or_weights, (EditOverlay, GGUFBase))
               else overlay_or_weights)
    xs = inputs() if x is None else x
    return np.argmax(forward(weights, xs), axis=1), xs


def accuracy(overlay_or_weights: EditOverlay | dict[str, np.ndarray],
             golden: np.ndarray, x: np.ndarray | None = None) -> float:
    pred, _ = predict(overlay_or_weights, x)
    return float(np.mean(pred == golden))


def build_subject_path() -> Path:
    return profiles.STATE_DIR / "bench" / "subject" / "subject.gguf"


def clean_contract(subject_path: Path | None = None) -> dict:
    """Compute golden predictions and class distribution from untouched subject."""
    base = GGUFBase(build_subject(subject_path))
    weights = {n: base.load(n) for n in TENSOR_NAMES}
    xs = inputs()
    labels = np.argmax(forward(weights, xs), axis=1)
    return {"sha256": hashlib.sha256(subject_path.read_bytes()).hexdigest() if subject_path else "",
            "labels": labels.tolist()}


