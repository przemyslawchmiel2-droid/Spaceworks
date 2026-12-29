"""GGUF tensor access and mixed-precision edit materialization (gguf-python).

Unchanged tensors are byte-copied in their original quantization; edited
tensors are stored as F16/F32 (which llama.cpp reads natively). No
requantization is needed, so IQ4_XS and other lookup-table quants are safe.
"""
from __future__ import annotations

from pathlib import Path
from typing import Iterable

import numpy as np
import gguf
from gguf import GGMLQuantizationType as GQT
from gguf import GGUFReader, GGUFWriter


def _kv_scalar(vtype: gguf.GGUFValueType, part: np.ndarray):
    val = part.item() if hasattr(part, "item") else part
    if vtype == gguf.GGUFValueType.BOOL:
        return bool(val)
    if vtype in (gguf.GGUFValueType.INT8, gguf.GGUFValueType.INT16,
                 gguf.GGUFValueType.INT32, gguf.GGUFValueType.INT64,
                 gguf.GGUFValueType.UINT8, gguf.GGUFValueType.UINT16,
                 gguf.GGUFValueType.UINT32, gguf.GGUFValueType.UINT64):
        return int(val)
    if vtype in (gguf.GGUFValueType.FLOAT32, gguf.GGUFValueType.FLOAT64):
        return float(val)
    if vtype == gguf.GGUFValueType.STRING:
        return bytes(part).rstrip(b"\x00").decode("utf-8", errors="replace")
    return val


def _kv_value(field) -> object:
    """Decode a GGUFReader field's value from its raw parts."""
    vtype = field.types[0]
    if vtype == gguf.GGUFValueType.STRING:
        return bytes(field.parts[4]).rstrip(b"\x00").decode("utf-8", errors="replace")
    if vtype == gguf.GGUFValueType.ARRAY:
        inner = field.types[1]
        count = int(field.parts[4][0])
        vals = []
        idx = 5
        for _ in range(count):
            if inner == gguf.GGUFValueType.STRING:
                strlen = int(field.parts[idx][0])
                vals.append(bytes(field.parts[idx + 1]).rstrip(b"\x00").decode("utf-8", errors="replace"))
                idx += 2
            else:
                vals.append(_kv_scalar(inner, field.parts[idx]))
                idx += 1
        return vals
    return _kv_scalar(vtype, field.parts[3])


def _copy_kv(writer: GGUFWriter, key: str, field) -> None:
    """Copy one metadata field preserving its exact GGUF value type."""
    vtype = field.types[0]
    value = _kv_value(field)
    if vtype == gguf.GGUFValueType.ARRAY:
        writer.add_key_value(key, value, vtype, field.types[1])
    else:
        writer.add_key_value(key, value, vtype)


class GGUFBase:
    """Read-only accessor for a GGUF model's tensors (dequantized on demand)."""

    def __init__(self, path: Path | str):
        self.path = Path(path)
        if not self.path.is_file():
            raise FileNotFoundError(self.path)
        self.reader = GGUFReader(str(self.path), "r")
        self._by_name = {t.name: t for t in self.reader.tensors}

    @property
    def metadata(self) -> dict:
        return {k: _kv_value(f) for k, f in self.reader.fields.items()
                if not k.startswith("GGUF.")}

    def close(self) -> None:
        """Release the underlying memmap (required before deleting GGUF on Windows)."""
        mmap = getattr(self.reader.data, "_mmap", None)
        self.reader.tensors = []
        self.reader.fields = {}
        self._by_name = {}
        if mmap is not None:
            try:
                mmap.close()
            except (ValueError, OSError):
                pass

    def __enter__(self):
        return self

    def __exit__(self, *_exc):
        self.close()

    def tensor_names(self) -> list[str]:
        return sorted(self._by_name)

    def info(self, name: str) -> dict:
        t = self._by_name[name]
        return {"name": name, "shape": [int(x) for x in t.shape],
                "dtype": t.tensor_type.name, "nbytes": int(t.n_bytes),
                "n_elements": int(t.n_elements)}

    def raw_bytes(self, name: str) -> bytes:
        t = self._by_name[name]
        return np.asarray(t.data, dtype=np.uint8).tobytes()

    def load(self, name: str) -> np.ndarray:
        t = self._by_name[name]
        return gguf.quants.dequantize(np.asarray(t.data), t.tensor_type)


def validate_edit(base: GGUFBase | None, name: str, array: np.ndarray, *,
                  reference: np.ndarray | None = None,
                  rescale_reference: np.ndarray | None = None,
                  max_norm_ratio: float = 0.1,
                  allow_rescale: bool = False) -> np.ndarray:
    """Enforce paper edit constraints + norm-growth cap; return float32 array.

    Comparison is against `reference` (the session's current weights), which is
    the pristine base for self-improvement or the damaged copy for repair.
    """
    if base is not None and name not in base._by_name:
        raise ValueError(f"Unknown tensor: {name}")
    arr = np.asarray(array, dtype=np.float32)
    if reference is None:
        if base is None:
            raise ValueError("Either base or reference is required")
        reference = base.load(name)
    else:
        reference = np.asarray(reference, dtype=np.float32)
    if list(arr.shape) != list(reference.shape):
        raise ValueError(f"Shape mismatch for {name}: {list(arr.shape)} != {list(reference.shape)}")
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"Non-finite values in edit for {name}")
    denom = float(np.linalg.norm(reference))
    if denom <= 0:
        raise ValueError(f"Zero-norm reference tensor: {name}")
    if not allow_rescale:
        rescale_ref = reference if rescale_reference is None else np.asarray(rescale_reference, dtype=np.float32)
        scale = float(np.sum(arr * rescale_ref) / np.sum(rescale_ref * rescale_ref))
        if np.max(np.abs(arr - scale * rescale_ref)) <= max(1e-5, 1e-6 * float(np.max(np.abs(rescale_ref)))):
            raise ValueError("Refused: edit is only a constant rescale of the base tensor")
    norm_ratio = float(np.linalg.norm(arr - reference) / denom)
    if norm_ratio > max_norm_ratio:
        raise ValueError(f"Refused: edit norm ratio {norm_ratio:.4f} > {max_norm_ratio}")
    return arr


def materialize_gguf(base: GGUFBase, out_path: Path | str,
                     edits: dict[str, np.ndarray], *, f16: bool = True) -> Path:
    """Write a full GGUF copy with edited tensors stored as F16/F32."""
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    arch = base.metadata.get("general.architecture") or "llama"
    writer = GGUFWriter(str(out_path), arch)
    for key, field in base.reader.fields.items():
        if key.startswith("GGUF.") or key == "general.architecture":
            continue
        try:
            _copy_kv(writer, key, field)
        except (TypeError, ValueError):
            continue
    for name in base.tensor_names():
        if name in edits:
            arr = np.asarray(edits[name], dtype=np.float16 if f16 else np.float32)
            writer.add_tensor(name, arr, raw_dtype=(GQT.F16 if f16 else GQT.F32))
        else:
            t = base._by_name[name]
            if t.tensor_type in (GQT.F16, GQT.F32, GQT.F64, GQT.I8, GQT.I16,
                                 GQT.I32, GQT.I64):
                writer.add_tensor(name, base.load(name), raw_dtype=t.tensor_type)
            else:
                writer.add_tensor(name, np.asarray(t.data, dtype=np.uint8),
                                  raw_dtype=t.tensor_type)
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()
    return out_path
