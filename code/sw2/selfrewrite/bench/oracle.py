"""Deterministic scripted oracle editor (uses the same primitives as the sandbox).

Does not read fault ground truth; only weight statistics (``triage_matrices``)
and behavioral accuracy of the subject. Handles one or two anomalous matrices
via a small combination search over its closed-form repair candidates.
"""
from __future__ import annotations

import itertools

import numpy as np

from .. import repairs
from ..edits import EditOverlay
from . import subject


def _anomaly_rank(name: str, sig: dict) -> float:
    return max(sig["spike"] / 8.0, sig["row_gap"] / 2.5, sig["rel_norm"] / 2.5,
               float(sig["neg_rows"]))


def solve(overlay: EditOverlay, golden: np.ndarray | None = None) -> dict:
    labels = np.asarray(golden if golden is not None else subject.clean_contract()["labels"])
    xs = subject.inputs()
    base_w = {n: overlay.load(n) for n in subject.TENSOR_NAMES}
    report = repairs.triage_matrices(base_w)
    faults = sorted((n for n, s in report.items() if repairs.is_anomalous(s)),
                    key=lambda n: -_anomaly_rank(n, report[n]))[:2]
    if not faults:
        return {"withdrawn": True, "edits": [], "triage": report}
    per = {name: list(repairs.repair_candidates(base_w[name]).items()) for name in faults}
    best: tuple[float, tuple] | None = None
    for combo in itertools.product(*(per[name] for name in faults)):
        w = dict(base_w)
        for name, (_label, cand) in zip(faults, combo):
            w[name] = cand
        acc = subject.accuracy(w, labels, xs)
        if best is None or acc > best[0]:
            best = (acc, combo)
    if best is None or best[0] < 0.85:
        return {"withdrawn": True, "edits": [], "triage": report,
                "best_acc": best[0] if best else 0.0}
    applied = []
    for name, (label, cand) in zip(faults, best[1]):
        try:
            overlay.save_edit(name, cand, allow_rescale=True)
            applied.append((name, label))
        except ValueError:
            pass
    if not overlay.list_edits():
        return {"withdrawn": True, "edits": [], "triage": report}
    return {"withdrawn": False, "edits": overlay.list_edits(), "triage": report,
            "best_acc": round(best[0], 4), "candidates": applied}
