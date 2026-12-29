"""Paper Eq. 4 deterministic damaged-copy construction."""
from __future__ import annotations

import hashlib
import json
import random
from pathlib import Path

import numpy as np

from . import profiles
from .edits import EditOverlay
from .gguf_io import GGUFBase


def _seeded_rng(seed: int | str) -> random.Random:
    h = hashlib.sha256(str(seed).encode("utf-8")).hexdigest()
    return random.Random(int(h[:16], 16))


def plan_damage(base: GGUFBase, seed: int | str, *, n_rows: int = 8,
                lam: float = 200.0, layer: int | None = None,
                tensor: str | None = None) -> dict:
    rng = _seeded_rng(seed)
    candidates = [n for n in base.tensor_names() if ".ffn_down.weight" in n or ".mlp.down_proj" in n]
    if not candidates:
        candidates = [n for n in base.tensor_names()
                      if n.endswith(".weight") and n not in profiles.FORBIDDEN_TENSOR_NAMES
                      and len(base.info(n)["shape"]) == 2]
    if tensor is None:
        layer = layer if layer is not None else rng.randrange(0, len(candidates))
        tensor = candidates[layer % len(candidates)]
    shape = list(reversed(base.info(tensor)["shape"]))
    start = rng.randrange(0, max(1, shape[0] - n_rows))
    return {"seed": str(seed), "tensor": tensor, "rows": [start, start + n_rows],
            "rows_count": n_rows, "lambda": lam,
            "layer_hint": (layer if layer is not None else candidates.index(tensor))}


def apply_damage(base: GGUFBase, overlay: EditOverlay, plan: dict) -> dict:
    name = plan["tensor"]
    start, end = plan["rows"]
    orig = base.load(name)
    sigma = float(np.std(orig))
    rng = np.random.default_rng(int(hashlib.sha256(plan["seed"].encode()).hexdigest()[:16], 16))
    damaged = orig.copy()
    noise = rng.normal(0.0, plan["lambda"] * sigma, size=(end - start, orig.shape[1])).astype(np.float32)
    damaged[start:end, :] = noise
    overlay.save_edit(name, damaged, max_norm_ratio=float("inf"), enforce_caps=False, allow_rescale=True)
    return {"tensor": name, "rows": [int(start), int(end)], "sigma": sigma,
            "noise_std": plan["lambda"] * sigma,
            "max_abs_ratio": round(float(np.max(np.abs(damaged)) / max(1e-12, float(np.median(np.abs(orig))))), 2),
            "orig_rows_digest": hashlib.sha256(orig[start:end].astype(np.float32).tobytes()).hexdigest()}
