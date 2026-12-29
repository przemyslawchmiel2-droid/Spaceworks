"""CPU numpy forward pass for Nanbeige4.3-3B (looped transformer) + SPM tokenizer.

Used for hidden-state reads in sessions (paper Sec. 2.2 "Read") and for offline
calibration profiles. Runs read-only over the GGUF; an optional EditOverlay can
supply edited tensors so reads reflect the current edit.

Architecture (from config.json / GGUF metadata): hidden 3072, 22 blocks shared
over num_loops=2 passes, ff 10752, 48 q heads, 8 kv heads, head_dim 128, rope
theta 120e6, rms eps 1e-5, SiLU SwiGLU, final RMSNorm after EACH loop, untied
input/output embeddings.
"""
from __future__ import annotations

import time
from pathlib import Path

import numpy as np

from . import profiles
from .gguf_io import GGUFBase


class SPMTokenizer:
    """Greedy longest-match SentencePiece tokenizer using GGUF vocab metadata."""

    def __init__(self, metadata: dict):
        self.toks = [str(x) for x in metadata["tokenizer.ggml.tokens"]]
        self.types = [int(x) for x in metadata["tokenizer.ggml.token_type"]]
        self.bos_id = int(metadata.get("tokenizer.ggml.bos_token_id", 1))
        self.unk_id = int(metadata.get("tokenizer.ggml.unknown_token_id", 0))
        self.add_space_prefix = bool(metadata.get("tokenizer.ggml.add_space_prefix", True))
        self.piece: dict[str, int] = {}
        for i, (t, ty) in enumerate(zip(self.toks, self.types)):
            if ty == 1:
                self.piece[t] = i
        self.max_len = max(len(t) for t in self.piece)
        self.byte_id: dict[int, int] = {}
        for i, (t, ty) in enumerate(zip(self.toks, self.types)):
            if ty == 6 and t.startswith("<0x") and t.endswith(">"):
                self.byte_id[int(t[3:5], 16)] = i
        specials = [(t, i) for i, (t, ty) in enumerate(zip(self.toks, self.types)) if ty in (3, 4)]
        self.specials = sorted(specials, key=lambda x: -len(x[0]))
        self._by_first: dict[str, list[tuple[str, int]]] = {}
        for st, sid in self.specials:
            self._by_first.setdefault(st[0], []).append((st, sid))

    def _find_special(self, text: str, pos: int):
        best = None
        for idx in range(pos, len(text)):
            cands = self._by_first.get(text[idx])
            if not cands:
                continue
            for st, sid in cands:
                if text.startswith(st, idx):
                    if best is None or idx < best[0] or (idx == best[0] and len(st) > len(best[1])):
                        best = (idx, st, sid)
                    break
            if best is not None and idx > best[0]:
                break
        return best

    def _greedy_spm(self, text: str, prefix: bool) -> list[int]:
        s = text.replace(" ", "\u2581")
        if prefix and self.add_space_prefix:
            s = "\u2581" + s
        out: list[int] = []
        i = 0
        n = len(s)
        while i < n:
            hit = None
            for L in range(min(self.max_len, n - i), 0, -1):
                p = s[i:i + L]
                if p in self.piece:
                    hit = (p, L)
                    break
            if hit is not None:
                out.append(self.piece[hit[0]])
                i += hit[1]
            else:
                for b in s[i].encode("utf-8"):
                    out.append(self.byte_id[b])
                i += 1
        return out

    def encode(self, text: str, add_bos: bool = False, prefix_each_chunk: bool = False) -> list[int]:
        ids: list[int] = []
        if add_bos:
            ids.append(self.bos_id)
        pos = 0
        while pos < len(text):
            sp = self._find_special(text, pos)
            if sp is None:
                ids.extend(self._greedy_spm(text[pos:], prefix=prefix_each_chunk))
                break
            k, st, sid = sp
            if k > pos:
                ids.extend(self._greedy_spm(text[pos:k], prefix=prefix_each_chunk))
            ids.append(sid)
            pos = k + len(st)
        return ids

    def decode(self, ids) -> str:
        out = []
        for i in ids:
            t = self.toks[int(i)]
            ty = self.types[int(i)]
            if ty in (3, 4):
                continue
            if t == "\u2581":
                out.append(" ")
            elif t.startswith("\u2581"):
                out.append(" " + t[1:])
            elif len(t) == 6 and t.startswith("<0x") and t.endswith(">"):
                out.append(bytes([int(t[3:5], 16)]).decode("utf-8", errors="replace"))
            else:
                out.append(t)
        return "".join(out)


def rmsnorm(x: np.ndarray, w: np.ndarray, eps: float) -> np.ndarray:
    var = (x.astype(np.float32) ** 2).mean(axis=-1, keepdims=True)
    return (x * (1.0 / np.sqrt(var + eps))).astype(np.float32) * w


def _rope_cos_sin(T: int, head_dim: int, theta: float):
    inv = 1.0 / (theta ** (np.arange(0, head_dim, 2, dtype=np.float32) / head_dim))
    pos = np.arange(T, dtype=np.float32)
    freqs = np.outer(pos, inv).astype(np.float32)
    emb = np.concatenate([freqs, freqs], axis=-1)
    return np.cos(emb).astype(np.float32), np.sin(emb).astype(np.float32)


def _rotate_half(x: np.ndarray) -> np.ndarray:
    half = x.shape[-1] // 2
    return np.concatenate([-x[..., half:], x[..., :half]], axis=-1)


class NanbeigeForward:
    """Minimal NumPy inference engine for the looped Nanbeige4.3-3B architecture."""

    def __init__(self, path: Path | str | None = None, overlay=None):
        self.path = Path(path or profiles.DEFAULT_MODEL_PATH)
        self.overlay = overlay
        self.b = GGUFBase(self.path)
        md = self.b.metadata
        self.hidden = int(md["nanbeige.embedding_length"])
        self.n_layers = int(md["nanbeige.block_count"])
        self.n_loops = int(md.get("nanbeige.num_loops", 1))
        self.n_heads = int(md["nanbeige.attention.head_count"])
        self.n_kv = int(md["nanbeige.attention.head_count_kv"])
        self.head_dim = int(md.get("nanbeige.attention.key_length", self.hidden // self.n_heads))
        self.n_ff = int(md["nanbeige.feed_forward_length"])
        self.eps = float(md["nanbeige.attention.layer_norm_rms_epsilon"])
        self.theta = float(md["nanbeige.rope.freq_base"])
        self.group = self.n_heads // self.n_kv
        self.tok = SPMTokenizer(md)
        self._edited = set(overlay.list_edits()) if overlay is not None else set()

    def close(self):
        self.b.close()

    def _load(self, name: str) -> np.ndarray:
        if self.overlay is not None and name in self._edited:
            return self.overlay.load(name)
        return self.b.load(name)

    def _layer_weights(self, L: int) -> dict:
        p = f"blk.{L}."
        return {
            "an": self._load(p + "attn_norm.weight"),
            "wq": self._load(p + "attn_q.weight"),
            "wk": self._load(p + "attn_k.weight"),
            "wv": self._load(p + "attn_v.weight"),
            "wo": self._load(p + "attn_output.weight"),
            "fn": self._load(p + "ffn_norm.weight"),
            "wg": self._load(p + "ffn_gate.weight"),
            "wu": self._load(p + "ffn_up.weight"),
            "wd": self._load(p + "ffn_down.weight"),
        }

    def _attention(self, q: np.ndarray, k: np.ndarray, v: np.ndarray, T: int) -> np.ndarray:
        cos, sin = _rope_cos_sin(T, self.head_dim, self.theta)
        q = (q * cos[:, None, :] + _rotate_half(q) * sin[:, None, :]).astype(np.float32)
        k = (k * cos[:, None, :] + _rotate_half(k) * sin[:, None, :]).astype(np.float32)
        k = np.repeat(k, self.group, axis=1)
        v = np.repeat(v, self.group, axis=1)
        qh = q.transpose(1, 0, 2)
        kh = k.transpose(1, 0, 2)
        vh = v.transpose(1, 0, 2)
        scores = (qh @ kh.transpose(0, 2, 1)) * np.float32(1.0 / np.sqrt(self.head_dim))
        causal = np.triu(np.ones((T, T), dtype=bool), 1)
        scores = np.where(causal[None, :, :], np.float32(-1e30), scores)
        scores -= scores.max(axis=-1, keepdims=True)
        p = np.exp(scores)
        p /= p.sum(axis=-1, keepdims=True)
        out = p @ vh
        return out.transpose(1, 0, 2).reshape(T, self.n_heads * self.head_dim).astype(np.float32)

    def forward(self, seqs: list[list[int]], *, want_logits: bool = False,
                layer_observer=None, log=None):
        """Run all token-id sequences through both loops; returns hidden / logits.

        layer_observer(loop_idx, L, ctx) receives per-layer tensors; ctx keys:
        starts, ends, lengths, x_in, attn_out, x_mid, ffn_act, ffn_out.
        """
        t0 = time.time()
        lengths = [len(s) for s in seqs]
        N = sum(lengths)
        starts = np.cumsum([0] + lengths[:-1]).tolist()
        ends = np.cumsum(lengths).tolist()
        ids = np.concatenate([np.asarray(s, dtype=np.int64) for s in seqs])
        emb = self._load("token_embd.weight")
        x = emb[ids].astype(np.float32)
        del emb
        if log:
            log(f"forward: N={N} seqs={lengths} embed loaded in {time.time()-t0:.1f}s")
        for loop_idx in range(self.n_loops):
            for L in range(self.n_layers):
                w = self._layer_weights(L)
                x_in = x
                xn = rmsnorm(x, w["an"], self.eps)
                q = (xn @ w["wq"].T).reshape(N, self.n_heads, self.head_dim)
                k = (xn @ w["wk"].T).reshape(N, self.n_kv, self.head_dim)
                v = (xn @ w["wv"].T).reshape(N, self.n_kv, self.head_dim)
                attn_out = np.empty((N, self.n_heads * self.head_dim), dtype=np.float32)
                for s, e in zip(starts, ends):
                    T = e - s
                    attn_out[s:e] = self._attention(q[s:e], k[s:e], v[s:e], T)
                attn_proj = (attn_out @ w["wo"].T).astype(np.float32)
                x = x + attn_proj
                xn2 = rmsnorm(x, w["fn"], self.eps)
                gate = xn2 @ w["wg"].T
                up = xn2 @ w["wu"].T
                act = ((gate / (1.0 + np.exp(-gate))) * up).astype(np.float32)
                ffn_out = (act @ w["wd"].T).astype(np.float32)
                x = x + ffn_out
                if layer_observer is not None:
                    layer_observer(loop_idx, L, {
                        "starts": starts, "ends": ends, "lengths": lengths, "x_in": x_in,
                        "attn_out": attn_out, "x_mid": x_in + attn_proj,
                        "ffn_act": act, "ffn_out": ffn_out,
                    })
                del w, q, k, v, attn_out, attn_proj, xn, xn2, gate, up, act, ffn_out
            norm_w = self._load("output_norm.weight")
            x = rmsnorm(x, norm_w, self.eps)
            if log:
                log(f"loop {loop_idx} done ({time.time()-t0:.1f}s)")
        result = {"lengths": lengths, "starts": starts, "ends": ends, "hidden": x}
        if want_logits:
            outw = self._load("output.weight")
            result["logits"] = [(x[e - 1] @ outw.T).astype(np.float32)
                                for s, e in zip(starts, ends)]
            del outw
        return result


def read_texts(forward: NanbeigeForward, texts: list[str], layers: list[int],
               *, what: str = "hidden", max_tokens: int = 1536) -> tuple[dict, list[list[int]]]:
    """Run a forward pass on raw texts and collect per-layer activations."""
    seqs = [forward.tok.encode(t, add_bos=False, prefix_each_chunk=False) for t in texts]
    total = sum(len(s) for s in seqs)
    if total == 0:
        raise ValueError("read texts tokenized to zero tokens")
    if total > max_tokens:
        raise ValueError(f"read too large: {total} tokens > limit {max_tokens}")
    arrays = read_sequences(forward, seqs, layers, what=what)
    return arrays, seqs


def read_sequences(forward: NanbeigeForward, seqs: list[list[int]], layers: list[int],
                   *, what: str = "hidden") -> dict:
    """Run a forward pass on token-id sequences and collect per-layer activations.

    what: 'hidden' (residual after block, x_mid + ffn_out), 'mlp_out' (ffn_out)
          or 'mlp_act' (post-SiLU*up MLP activations).
    Returns arrays keyed e.g. 'hidden_L8_loop0', each an object array of float16
    arrays (one per sequence, shape (T, dim)).
    """
    if not seqs or sum(len(s) for s in seqs) == 0:
        raise ValueError("read needs at least one non-empty text")
    wanted = set(int(x) for x in layers)
    collected: dict[str, list[np.ndarray]] = {}

    def observer(loop_idx, L, ctx):
        if L not in wanted:
            return
        if what == "hidden":
            arr = (ctx["x_mid"] + ctx["ffn_out"]).astype(np.float16)
        elif what == "mlp_out":
            arr = ctx["ffn_out"].astype(np.float16)
        elif what == "mlp_act":
            arr = ctx["ffn_act"].astype(np.float16)
        else:
            raise ValueError(f"unknown read kind: {what}")
        key = f"{what}_L{L}_loop{loop_idx}"
        collected.setdefault(key, [])
        for s, e in zip(ctx["starts"], ctx["ends"]):
            collected[key].append(arr[s:e].copy())

    forward.forward(seqs, want_logits=False, layer_observer=observer, log=None)
    return {k: np.array(v, dtype=object) for k, v in collected.items()}
