"""Gradient-free, closed-form weight-triage and repair operators (FWSP-inspired).

Pure numpy; shared by the sandbox (available to the model) and the scripted oracle.
All statistics are robust to a minority of corrupted rows (median-based).
"""
from __future__ import annotations

import numpy as np


def triage_matrix(w: np.ndarray) -> dict:
    """Anomaly signals for one 2-D weight matrix."""
    w = np.asarray(w, dtype=np.float32)
    abs_w = np.abs(w)
    med_abs = float(np.median(abs_w))
    row_norms = np.linalg.norm(w, axis=1)
    med_row = np.median(w, axis=0)
    denom = np.maximum(1e-12, row_norms * float(np.linalg.norm(med_row)))
    corr = (w @ med_row) / denom
    return {
        "spike": round(float(np.max(abs_w)) / max(1e-12, med_abs), 3),
        "row_gap": round(float(np.median(row_norms)) / max(1e-12, float(np.min(row_norms))), 3),
        "neg_rows": int(np.sum(corr < -0.5)),
        "norm": round(float(np.linalg.norm(w)), 4),
        "row_min": round(float(np.min(row_norms)), 4),
        "row_median": round(float(np.median(row_norms)), 4),
    }


def triage_matrices(mats: dict[str, np.ndarray]) -> dict[str, dict]:
    """Triage a set of matrices; adds `rel_norm` (norm / median matrix norm)."""
    out = {name: triage_matrix(w) for name, w in mats.items()}
    norms = [v["norm"] for v in out.values() if v["norm"] > 0]
    med = float(np.median(norms)) if norms else 1.0
    for v in out.values():
        v["rel_norm"] = round(v["norm"] / max(1e-12, med), 3)
    return out


def is_anomalous(sig: dict) -> bool:
    return (sig["spike"] > 8.0 or sig["row_gap"] > 2.5
            or sig["rel_norm"] > 2.5 or sig["neg_rows"] > 1)


def clip_outliers(w: np.ndarray, tau: float = 15.0) -> np.ndarray:
    """Row-robust tauclip: clamp entries at tau * median healthy row scale / sqrt(cols)."""
    w = np.asarray(w, dtype=np.float32)
    row_norms = np.linalg.norm(w, axis=1)
    scale = float(np.median(row_norms)) / max(1.0, float(np.sqrt(w.shape[1])))
    limit = float(tau) * scale
    return np.clip(w, -limit, limit).astype(np.float32)


def replace_anomalous_rows(w: np.ndarray, lo: float = 0.35, hi: float = 3.0) -> np.ndarray:
    """Replace rows whose norm falls outside [lo, hi] x median row norm."""
    w = np.asarray(w, dtype=np.float32)
    norms = np.linalg.norm(w, axis=1)
    med = float(np.median(norms))
    keep = (norms >= lo * med) & (norms <= hi * med)
    out = w.copy()
    if keep.any() and not keep.all():
        out[~keep] = np.median(w[keep], axis=0)
    return out.astype(np.float32)


def fix_negated_rows(w: np.ndarray, corr_thresh: float = -0.5) -> np.ndarray:
    """Flip rows anti-correlated with the median row direction back to positive."""
    w = np.asarray(w, dtype=np.float32)
    med = np.median(w, axis=0)
    corr = (w @ med) / np.maximum(1e-12, np.linalg.norm(w, axis=1) * float(np.linalg.norm(med)))
    out = w.copy()
    out[corr < corr_thresh] *= -1.0
    return out.astype(np.float32)


def repair_candidates(w: np.ndarray) -> dict[str, np.ndarray]:
    """Closed-form candidate edits for one anomalous matrix (highest-yield first).

    Order matters: an LLM editor with a small turn budget should try the
    structured repairs (row replacement, sign fix, scaling, mid-tau clip)
    before the exhaustive variants.
    """
    w = np.asarray(w, dtype=np.float32)
    out: dict[str, np.ndarray] = {
        "replace_anomalous_rows": replace_anomalous_rows(w),
        "fix_negated_rows": fix_negated_rows(w),
        "scale:0.25": (w * 0.25).astype(np.float32),
        "clip_outliers:4": clip_outliers(w, 4.0),
        "scale:0.5": (w * 0.5).astype(np.float32),
        "clip_outliers:6": clip_outliers(w, 6.0),
        "clip_outliers:2": clip_outliers(w, 2.0),
        "clip_outliers:15": clip_outliers(w, 15.0),
        "scale:0.3": (w * 0.3).astype(np.float32),
        "scale:0.4": (w * 0.4).astype(np.float32),
        "scale:0.6": (w * 0.6).astype(np.float32),
        "scale:0.8": (w * 0.8).astype(np.float32),
        "scale:1.25": (w * 1.25).astype(np.float32),
        "scale:2.0": (w * 2.0).astype(np.float32),
        "scale:4.0": (w * 4.0).astype(np.float32),
        "scale:0.2": (w * 0.2).astype(np.float32),
        "clip_outliers:10": clip_outliers(w, 10.0),
        "clip_outliers:8": clip_outliers(w, 8.0),
        "clip_outliers:5": clip_outliers(w, 5.0),
        "clip_outliers:3": clip_outliers(w, 3.0),
        "clip_outliers:1.5": clip_outliers(w, 1.5),
    }
    return out
