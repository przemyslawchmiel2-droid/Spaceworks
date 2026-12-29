"""Persistent per-session weight-edit overlay with paper edit constraints."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np

from ..common import atomic_write, digest_bytes
from . import profiles
from .gguf_io import GGUFBase, validate_edit


class EditOverlay:
    """Overlay of same-shape tensor edits over an immutable base GGUF."""

    def __init__(self, root: Path | str, base: GGUFBase | Path | str, *,
                 max_tensors: int | None = None,
                 max_param_fraction: float | None = None,
                 max_norm_ratio: float = 0.1):
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        self.tensor_dir = self.root / "tensors"
        self.tensor_dir.mkdir(parents=True, exist_ok=True)
        self.manifest_path = self.root / "overlay.json"
        self.base = base if isinstance(base, GGUFBase) else GGUFBase(base)
        self.max_tensors = max_tensors or profiles.BUDGETS["max_edit_tensors"]
        self.max_param_fraction = (max_param_fraction if max_param_fraction is not None
                                   else profiles.BUDGETS["max_edit_param_fraction"])
        self.max_norm_ratio = max_norm_ratio
        self.manifest: dict = (json.loads(self.manifest_path.read_text(encoding="utf-8"))
                               if self.manifest_path.is_file()
                               else {"base": str(self.base.path), "edits": {}})

    def _save_manifest(self) -> None:
        atomic_write(self.manifest_path, json.dumps(self.manifest, indent=2, sort_keys=True) + "\n")

    def reload(self) -> None:
        """Sync in-memory manifest with edits written by the sandbox worker."""
        if self.manifest_path.is_file():
            self.manifest = json.loads(self.manifest_path.read_text(encoding="utf-8"))

    @staticmethod
    def _filename(name: str) -> str:
        return hashlib.sha256(name.encode("utf-8")).hexdigest()[:24] + ".bin"

    def _forbidden(self, name: str) -> bool:
        return (name in profiles.FORBIDDEN_TENSOR_NAMES
                or any(name.startswith(p) for p in profiles.FORBIDDEN_TENSOR_PREFIXES))

    def total_params(self) -> int:
        """Changed parameters vs the pristine base across all saved edits.

        Sparse rank-1 edits (e.g. 160 columns of a down-projection) change a small
        number of entries; charge only entries that actually differ from base, as
        in the WSP literature (131,072 changed weights = 0.016% of the model).
        """
        return sum(int(e.get("changed_params", e["n_params"])) for e in self.manifest["edits"].values())

    def changed_param_fraction(self) -> float:
        total = sum(t.n_elements for t in self.base.reader.tensors)
        return self.total_params() / total if total else 0.0

    def list_edits(self) -> list[str]:
        return sorted(self.manifest["edits"])

    def load_original(self, name: str) -> np.ndarray:
        return self.base.load(name)

    def load(self, name: str) -> np.ndarray:
        entry = self.manifest["edits"].get(name)
        if entry is None:
            return self.base.load(name)
        path = self.tensor_dir / entry["file"]
        if not path.is_file():
            # Manifest raced with a worker drop: resync and fall back to base weights.
            self.reload()
            entry = self.manifest["edits"].get(name)
            if entry is None or not (self.tensor_dir / entry["file"]).is_file():
                if name in self.manifest["edits"]:
                    self.manifest["edits"].pop(name, None)
                    self._save_manifest()
                return self.base.load(name)
            path = self.tensor_dir / entry["file"]
        arr = np.frombuffer(path.read_bytes(), dtype=np.float32).reshape(entry["shape"])
        return arr.copy()

    def save_edit(self, name: str, array: np.ndarray, *,
                  max_norm_ratio: float | None = None,
                  enforce_caps: bool = True,
                  allow_rescale: bool = False) -> dict:
        if self._forbidden(name):
            raise ValueError(f"Refused: tensor is outside editable scope: {name}")
        if enforce_caps and name not in self.manifest["edits"] and len(self.manifest["edits"]) >= self.max_tensors:
            raise ValueError("Refused: edit tensor cap reached")
        reference = self.load(name)
        orig = self.base.load(name)
        cap = self.max_norm_ratio if max_norm_ratio is None else max_norm_ratio
        arr = validate_edit(self.base, name, array, reference=reference,
                            rescale_reference=orig, max_norm_ratio=cap,
                            allow_rescale=allow_rescale or getattr(self, "allow_rescale", False))
        changed = int(np.count_nonzero(arr != orig))
        if enforce_caps:
            prior = self.manifest["edits"].get(name)
            old_changed = (int(prior.get("changed_params", prior["n_params"])) if prior else 0)
            new_params = self.total_params() - old_changed + changed
            total = sum(t.n_elements for t in self.base.reader.tensors)
            if total and new_params / total > self.max_param_fraction:
                raise ValueError("Refused: edit parameter fraction cap reached")
        f16 = arr.astype(np.float16)
        payload = f16.astype(np.float32).tobytes()
        fn = self._filename(name)
        atomic_write(self.tensor_dir / fn, payload)
        entry = {
            "name": name, "file": fn, "shape": list(arr.shape), "dtype": "float16",
            "n_params": int(arr.size), "changed_params": changed,
            "orig_digest": digest_bytes(orig.astype(np.float32).tobytes()),
            "digest": digest_bytes(payload),
            "norm_ratio": round(float(np.linalg.norm(arr - orig) / np.linalg.norm(orig)), 6),
        }
        self.manifest["edits"][name] = entry
        self._save_manifest()
        return entry

    def drop_edit(self, name: str) -> bool:
        entry = self.manifest["edits"].pop(name, None)
        if entry is None:
            return False
        (self.tensor_dir / entry["file"]).unlink(missing_ok=True)
        self._save_manifest()
        return True

    def edits_dict(self) -> dict[str, np.ndarray]:
        return {name: self.load(name) for name in self.list_edits()}

    def digest(self) -> str:
        return digest_bytes(json.dumps(
            {k: v["digest"] for k, v in sorted(self.manifest["edits"].items())},
            sort_keys=True).encode("utf-8"))

    def materialize(self, out_path: Path | str, *, f16: bool = True) -> Path:
        from .gguf_io import materialize_gguf
        return materialize_gguf(self.base, out_path, self.edits_dict(), f16=f16)


def helpers_namespace(base: GGUFBase, overlay: EditOverlay) -> dict:
    """Closed-form, gradient-free edit primitives (FWSP / Steer2Edit / paper)."""
    def layer_output_matrices(layer: int) -> list[str]:
        prefix = f"blk.{layer}."
        return sorted(n for n in base.tensor_names()
                      if n.startswith(prefix) and n.endswith(".weight")
                      and ("attn_output" in n or "ffn_down" in n or "o_proj" in n or "down_proj" in n))

    def unit_vector(v) -> np.ndarray:
        arr = np.asarray(v, dtype=np.float32).reshape(-1)
        n = float(np.linalg.norm(arr))
        if n <= 0:
            raise ValueError("zero vector")
        return arr / n

    def mean_direction(a, b) -> np.ndarray:
        """Unit difference of two group-mean activation vectors."""
        ma = np.asarray(a, dtype=np.float32).reshape(-1).mean(axis=0)
        mb = np.asarray(b, dtype=np.float32).reshape(-1).mean(axis=0)
        return unit_vector(ma - mb)

    def remove_direction(W, u, alpha: float = 0.05) -> np.ndarray:
        """Rank-one attenuation along a unit direction (paper / Steer2Edit primitive).

        Accepts u with length == W.shape[0] (left: W - alpha u u^T W),
        length == W.shape[1] (right: W - alpha W u u^T), or a matrix with the
        same shape as W (uses its mean row direction).
        """
        w = np.asarray(W, dtype=np.float32)
        if w.ndim != 2:
            raise ValueError("W must be 2-D")
        raw = np.asarray(u, dtype=np.float32)
        if raw.ndim == 2 and raw.shape == w.shape:
            raw = raw.mean(axis=1)
        uv = unit_vector(raw)
        if uv.size == w.shape[0]:
            return w - float(alpha) * np.outer(uv, uv @ w)
        if uv.size == w.shape[1]:
            return w - float(alpha) * np.outer(w @ uv, uv)
        raise ValueError(f"direction dim {uv.size} must be rows ({w.shape[0]}) or cols ({w.shape[1]})")

    from . import repairs

    def _editable_2d_names() -> list:
        out = []
        for n in base.tensor_names():
            if overlay._forbidden(n):
                continue
            if len(base.info(n)["shape"]) == 2:
                out.append(n)
        return out

    def tensor_stats(name: str) -> dict:
        """Raw statistics for one 2-D tensor (shape / spike / row_gap / neg_rows / norm)."""
        w = overlay.load(name)
        sig = repairs.triage_matrix(w)
        sig["rel_norm"] = 1.0
        sig["shape"] = list(w.shape)
        return sig

    def triage_matrices(names=None, max_tensors: int = 10) -> dict:
        """Per-matrix statistics for up to max_tensors editable 2-D tensors.

        Defaults to an even sample across the model (the full 3B model has 154
        matrices and would exceed the sandbox time budget). Pass an explicit
        ``names`` list to inspect specific tensors. The damage thresholds are
        calibrated for corrupted copies (tiny subject / repair mode); naturally
        spiky matrices of a healthy real LLM can trip them.
        """
        if names is None:
            pool = _editable_2d_names()
            if len(pool) > max_tensors:
                step = max(1, len(pool) // max_tensors)
                names = pool[::step][:max_tensors]
            else:
                names = pool
        mats = {n: overlay.load(n) for n in names}
        report = repairs.triage_matrices(mats)
        for sig in report.values():
            sig["anomalous"] = repairs.is_anomalous(sig)
        return report

    def clip_outliers(W, tau: float = 15.0) -> np.ndarray:
        """Row-robust tauclip (median healthy row scale)."""
        return repairs.clip_outliers(W, tau)

    def replace_anomalous_rows(W, lo: float = 0.35, hi: float = 3.0) -> np.ndarray:
        """Replace rows whose norm is outside [lo, hi] x median row norm."""
        return repairs.replace_anomalous_rows(W, lo, hi)

    def fix_negated_rows(W) -> np.ndarray:
        """Flip rows anti-correlated with the median row direction."""
        return repairs.fix_negated_rows(W)

    def repair_candidates(W) -> dict:
        """Deterministic map label -> candidate edited matrix for one anomalous matrix."""
        return repairs.repair_candidates(W)

    def contrastive_filter(diff: np.ndarray, keep: np.ndarray, *, alpha: float = 1.0) -> np.ndarray:
        """CCF-style rank-one retention filter direction from activation contrasts."""
        d = np.asarray(diff, dtype=np.float32).reshape(-1)
        k = np.asarray(keep, dtype=np.float32).reshape(-1)
        denom = float(np.dot(k, k))
        if denom <= 0:
            return unit_vector(d)
        proj = (float(np.dot(d, k)) / denom) * k
        return unit_vector(d - float(alpha) * proj)

    # ----- weight-only residual directions (read-only embeddings / norms) -----
    _tok_index_cache: dict = {}

    def _token_index() -> dict:
        if not _tok_index_cache:
            for i, t in enumerate(base.metadata.get("tokenizer.ggml.tokens") or []):
                _tok_index_cache.setdefault(str(t), i)
        return _tok_index_cache

    def token_direction(add_tokens, subtract_tokens) -> np.ndarray:
        """Residual-space unit direction from output-embedding rows (read-only).

        add_tokens / subtract_tokens: lists of exact vocab spellings (e.g.
        '▁Wait', '\\x3c/think\\x3e') or integer token ids. Uses
        output.weight * output_norm.weight (the final RMSNorm-scaled unembedding)
        so the direction lives in the same pre-norm residual space as ffn_down
        columns. Never modifies output.weight / token_embd / output_norm.
        """
        idx = _token_index()

        def _ids(xs):
            out = []
            for x in xs or []:
                if isinstance(x, (int, np.integer)):
                    out.append(int(x))
                elif str(x) in idx:
                    out.append(idx[str(x)])
                else:
                    raise ValueError(
                        f"unknown token {x!r}; pass exact vocab spelling (e.g. '▁Wait') or an int id")
            return out

        add_ids, sub_ids = _ids(add_tokens), _ids(subtract_tokens)
        if not add_ids or not sub_ids:
            raise ValueError("token_direction needs non-empty add_tokens and subtract_tokens")
        norm_w = base.load("output_norm.weight").astype(np.float32)
        outw = base.load("output.weight").astype(np.float32)
        raw = (outw[add_ids].astype(np.float32).mean(axis=0)
               - outw[sub_ids].astype(np.float32).mean(axis=0)) * norm_w
        return unit_vector(raw)

    def overthinking_direction() -> np.ndarray:
        """Residual direction toward self-doubt words and away from closing thought."""
        idx = _token_index()
        words = ["▁Wait", "Wait", "▁wait", "▁Alternatively", "Alternatively",
                 "▁alternatively", "▁Hold", "Hold", "▁Hmm", "▁Actually",
                 "Actually", "▁Let", "▁But"]
        present = [w for w in words if w in idx]
        close = "\x3c/think\x3e"
        if not present or close not in idx:
            raise ValueError("model vocabulary lacks the think-close token or trigger tokens")
        return token_direction(present, [close])

    def close_direction() -> np.ndarray:
        """Residual unit direction that raises the think-close logit under the final norm.

        unit(output.weight[close] * output_norm.weight); read-only, never edits those tensors.
        """
        idx = _token_index()
        close = "\x3c/think\x3e"
        if close not in idx:
            raise ValueError("model vocabulary lacks the think-close token")
        norm_w = base.load("output_norm.weight").astype(np.float32)
        outw = base.load("output.weight").astype(np.float32)
        return unit_vector(outw[idx[close]].astype(np.float32) * norm_w)

    def reasoning_gate_direction() -> np.ndarray:
        """Unit ffn-activation gate that is high during reasoning and ~0 at prompt end.

        Calibrated offline on practice-split base activations at block 21 loop 1
        (prompt-orthogonalized mean of early reasoning tokens) and shipped in
        state/selfrewrite/calibration/reasoning_gate_v1.npy. Read-only copy.
        """
        path = profiles.STATE_DIR / "calibration" / "reasoning_gate_v1.npy"
        if not path.is_file():
            raise ValueError("reasoning gate calibration file is missing")
        v = np.load(path).astype(np.float32).reshape(-1)
        return unit_vector(v)

    def ablate_columns(W, u, top_k: int = 160, alpha: float = 6.0,
                       signed: bool = True) -> np.ndarray:
        """Sparse rank-1 projection of the top_k columns of W along residual direction u.

        W must have residual-space rows (e.g. ffn_down with loaded shape
        [hidden, ffn]). Columns are ranked by u . w_c (signed=True: largest
        positive projection = columns writing along +u; signed=False: |u . w_c|),
        then for the selected columns w_c <- w_c - alpha * (u . w_c) * u. With
        alpha > 1 those columns flip through -u. All other columns are left
        bit-identical, so a sparse edit only changes top_k * rows entries.
        """
        w = np.asarray(W, dtype=np.float32)
        uv = unit_vector(u)
        if w.ndim != 2 or uv.size != w.shape[0]:
            raise ValueError(
                f"direction dim {uv.size} must equal rows {w.shape[0]} (W shape {w.shape})")
        s = uv @ w
        k = max(1, min(int(top_k), s.size))
        rank = s if signed else np.abs(s)
        idx = np.argpartition(-rank, k - 1)[:k]
        out = w.copy()
        out[:, idx] -= float(alpha) * np.outer(uv, s[idx])
        return out

    def norm_report(name: str) -> dict:
        orig = overlay.load_original(name)
        cur = overlay.load(name)
        return {"name": name, "delta_norm_ratio": round(
            float(np.linalg.norm(cur - orig) / max(1e-12, float(np.linalg.norm(orig)))), 6)}

    return {
        "base": base, "overlay": overlay,
        "load": overlay.load, "load_original": overlay.load_original,
        "save_edit": overlay.save_edit, "drop_edit": overlay.drop_edit,
        "list_edits": overlay.list_edits, "tensor_names": base.tensor_names,
        "tensor_info": base.info,
        "layer_output_matrices": layer_output_matrices,
        "unit_vector": unit_vector, "mean_direction": mean_direction,
        "remove_direction": remove_direction, "clip_outliers": clip_outliers,
        "token_direction": token_direction, "overthinking_direction": overthinking_direction,
        "close_direction": close_direction, "reasoning_gate_direction": reasoning_gate_direction,
        "ablate_columns": ablate_columns,
        "triage_matrices": triage_matrices, "tensor_stats": tensor_stats,
        "repair_candidates": repair_candidates,
        "replace_anomalous_rows": replace_anomalous_rows,
        "fix_negated_rows": fix_negated_rows,
        "contrastive_filter": contrastive_filter, "norm_report": norm_report,
    }
