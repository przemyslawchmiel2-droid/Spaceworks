"""Paired-test statistics (paper Eq. 3) and exact significance helpers."""
from __future__ import annotations

import math
from typing import Iterable, Sequence


def paired_delta(base: Sequence[float], edit: Sequence[float]) -> dict:
    """Paired mean change and standard error over matched problem outcomes."""
    if len(base) != len(edit):
        raise ValueError("paired series must have the same length")
    n = len(base)
    if n == 0:
        return {"n": 0, "delta": 0.0, "se": 0.0, "n_up": 0, "n_down": 0,
                "base_rate": 0.0, "edit_rate": 0.0, "z": 0.0}
    diffs = [float(e) - float(b) for b, e in zip(base, edit)]
    mean = sum(diffs) / n
    var = sum((d - mean) ** 2 for d in diffs) / (n - 1) if n > 1 else 0.0
    se = math.sqrt(var / n) if n > 1 else 0.0
    n_up = sum(1 for b, e in zip(base, edit) if e > b)
    n_down = sum(1 for b, e in zip(base, edit) if e < b)
    return {
        "n": n,
        "delta": round(mean, 6),
        "se": round(se, 6),
        "n_up": n_up,
        "n_down": n_down,
        "base_rate": round(sum(base) / n, 6),
        "edit_rate": round(sum(edit) / n, 6),
        "z": round(mean / se, 4) if se > 0 else 0.0,
    }


def mcnemar_exact(n_up: int, n_down: int, *, one_sided: bool = False) -> float:
    """Exact binomial p-value for paired discordant counts.

    one_sided tests only the improvement direction (more up than down)."""
    n = n_up + n_down
    if n == 0:
        return 1.0
    if one_sided:
        k = max(n_up, n_down)
        tail = sum(math.comb(n, i) for i in range(k, n + 1)) / (2.0 ** n)
        if n_up < n_down:
            return 1.0
        return min(1.0, tail)
    k = min(n_up, n_down)
    tail = sum(math.comb(n, i) for i in range(k + 1)) / (2.0 ** n)
    return min(1.0, 2.0 * tail)


def paired_verdict(base: Iterable[float], edit: Iterable[float],
                   *, min_delta: float = 0.0, max_p: float = 0.05) -> dict:
    """Gate an edit: directionally significant improvement, no meaningful regression."""
    stats = paired_delta(list(base), list(edit))
    p = mcnemar_exact(stats["n_up"], stats["n_down"], one_sided=True)
    n_disc = int(stats["n_up"]) + int(stats["n_down"])
    p_exact = (sum(math.comb(n_disc, i) for i in range(int(stats["n_up"]), n_disc + 1))
               / (2.0 ** n_disc)) if n_disc else 1.0
    stats["p_value"] = round(p, 6)
    # Keep the decision value p_value unchanged; also report the unclipped one-sided tail
    # and label the wrong-direction short-circuit so "exact" fields can be recomputed.
    stats["p_exact"] = round(min(1.0, p_exact), 6)
    stats["p_clipped"] = bool(n_disc > 0 and stats["n_up"] < stats["n_down"])
    stats["accepted"] = (
        stats["n"] > 0 and stats["delta"] >= min_delta
        and stats["n_up"] > stats["n_down"] and p <= max_p
    )
    return stats


def task_verdict(base_passed, edit_passed, base_cut, edit_cut, *,
                 min_delta: float = 0.0, max_p: float = 0.05,
                 max_regress_p: float = 0.10) -> dict:
    """Paper-task gate: accuracy improves OR completion improves, without accuracy loss.

    Completion = not cut at the token limit. Alpha is split across the two OR arms (one-sided
    exact McNemar p <= max_p each, so overall false-pass ~0.10 rather than ~0.20). An edit is
    rejected if accuracy is significantly lower (one-sided exact McNemar on regressions,
    p <= max_regress_p; 4-of-4 net regressions give p=0.0625 and are caught).
    """
    n = len(base_passed)
    if not (len(edit_passed) == len(base_cut) == len(edit_cut) == n):
        raise ValueError("paired series must have the same length")
    acc = paired_verdict(base_passed, edit_passed, min_delta=min_delta, max_p=max_p)
    bf = [0.0 if c else 1.0 for c in base_cut]
    ef = [0.0 if c else 1.0 for c in edit_cut]
    fin = paired_verdict(bf, ef, min_delta=min_delta, max_p=max_p)
    p_reg = mcnemar_exact(acc["n_down"], acc["n_up"], one_sided=True)
    acc_regressed = bool(acc["n_down"] > acc["n_up"] and p_reg <= max_regress_p)
    submitted = bool((acc["accepted"] or fin["accepted"]) and not acc_regressed)
    out = dict(acc)
    base_fin = sum(bf) / n if n else 0.0
    edit_fin = sum(ef) / n if n else 0.0
    out.update({
        "accepted": submitted,
        "accuracy_accepted": bool(acc["accepted"]),
        "finished_accepted": bool(fin["accepted"]),
        "accuracy_regressed": acc_regressed,
        "accuracy_regression_p": round(p_reg, 6),
        "base_cut": round(1.0 - base_fin, 4),
        "edit_cut": round(1.0 - edit_fin, 4),
        "cut_delta": round((1.0 - edit_fin) - (1.0 - base_fin), 4),
        "base_finished": round(base_fin, 4),
        "edit_finished": round(edit_fin, 4),
        "finished_delta": round(edit_fin - base_fin, 4),
        "finished_n_up": fin["n_up"],
        "finished_n_down": fin["n_down"],
        "finished_p_value": fin["p_value"],
        "finished_p_exact": fin.get("p_exact"),
        "finished_p_clipped": fin.get("p_clipped"),
    })
    return out


def score_pass_rate(outcomes: Sequence[bool]) -> float:
    return sum(1 for x in outcomes if x) / len(outcomes) if outcomes else 0.0
