"""Minimal GGUF metadata reader (stdlib only).

Reads just enough of the GGUF header to size a model for the dispatcher:
architecture, layer count, embedding width, attention head counts, MoE expert
counts and the quantisation type. Tensor data is never touched.
"""

from __future__ import annotations

import os
import struct
from typing import Any, BinaryIO

GGUF_MAGIC = b"GGUF"

TYPE_UINT8 = 0
TYPE_INT8 = 1
TYPE_UINT16 = 2
TYPE_INT16 = 3
TYPE_UINT32 = 4
TYPE_INT32 = 5
TYPE_FLOAT32 = 6
TYPE_BOOL = 7
TYPE_STRING = 8
TYPE_ARRAY = 9
TYPE_UINT64 = 10
TYPE_INT64 = 11
TYPE_FLOAT64 = 12

FIXED_SIZES = {
    TYPE_UINT8: 1,
    TYPE_INT8: 1,
    TYPE_UINT16: 2,
    TYPE_INT16: 2,
    TYPE_UINT32: 4,
    TYPE_INT32: 4,
    TYPE_FLOAT32: 4,
    TYPE_BOOL: 1,
    TYPE_UINT64: 8,
    TYPE_INT64: 8,
    TYPE_FLOAT64: 8,
}

# GGUF general.file_type values we care about.
# Mirrors LlamaFileType in llama.cpp's gguf-py/gguf/constants.py - keep in sync.
FILE_TYPE_NAMES = {
    0: "ALL_F32",
    1: "MOSTLY_F16",
    2: "MOSTLY_Q4_0",
    3: "MOSTLY_Q4_1",
    4: "MOSTLY_Q4_1_SOME_F16",
    # 5 and 6 were removed (Q4_2 / Q4_3)
    7: "MOSTLY_Q8_0",
    8: "MOSTLY_Q5_0",
    9: "MOSTLY_Q5_1",
    10: "MOSTLY_Q2_K",
    11: "MOSTLY_Q3_K_S",
    12: "MOSTLY_Q3_K_M",
    13: "MOSTLY_Q3_K_L",
    14: "MOSTLY_Q4_K_S",
    15: "MOSTLY_Q4_K_M",
    16: "MOSTLY_Q5_K_S",
    17: "MOSTLY_Q5_K_M",
    18: "MOSTLY_Q6_K",
    19: "MOSTLY_IQ2_XXS",
    20: "MOSTLY_IQ2_XS",
    21: "MOSTLY_Q2_K_S",
    22: "MOSTLY_IQ3_XS",
    23: "MOSTLY_IQ3_XXS",
    24: "MOSTLY_IQ1_S",
    25: "MOSTLY_IQ4_NL",
    26: "MOSTLY_IQ3_S",
    27: "MOSTLY_IQ3_M",
    28: "MOSTLY_IQ2_S",
    29: "MOSTLY_IQ2_M",
    30: "MOSTLY_IQ4_XS",
    31: "MOSTLY_IQ1_M",
    32: "MOSTLY_BF16",
    # 33-35 were removed (Q4_0_4_4 / Q4_0_4_8 / Q4_0_8_8)
    36: "MOSTLY_TQ1_0",
    37: "MOSTLY_TQ2_0",
    38: "MOSTLY_MXFP4_MOE",
    39: "MOSTLY_NVFP4",
    40: "MOSTLY_Q1_0",
    41: "MOSTLY_Q2_0",
    42: "MOSTLY_F8_E4M3",
    1024: "GUESSED",
}

# Rough bits-per-weight for the quant types above, used only for sanity checks.
_BITS_PER_WEIGHT = {
    "ALL_F32": 32.0,
    "MOSTLY_F16": 16.0,
    "MOSTLY_BF16": 16.0,
    "MOSTLY_F8_E4M3": 8.0,
    "MOSTLY_Q8_0": 8.0,
    "MOSTLY_Q6_K": 6.5,
    "MOSTLY_Q5_K_M": 5.5,
    "MOSTLY_Q5_K_S": 5.0,
    "MOSTLY_Q5_1": 5.5,
    "MOSTLY_Q5_0": 5.0,
    "MOSTLY_Q4_K_M": 4.8,
    "MOSTLY_Q4_K_S": 4.5,
    "MOSTLY_Q4_1": 4.5,
    "MOSTLY_Q4_0": 4.0,
    "MOSTLY_Q3_K_L": 3.9,
    "MOSTLY_Q3_K_M": 3.7,
    "MOSTLY_Q3_K_S": 3.4,
    "MOSTLY_Q2_K": 2.7,
    "MOSTLY_Q2_K_S": 2.5,
    "MOSTLY_IQ4_XS": 4.3,
    "MOSTLY_IQ4_NL": 4.5,
    "MOSTLY_IQ3_M": 3.9,
    "MOSTLY_IQ3_S": 3.5,
    "MOSTLY_IQ3_XXS": 3.3,
    "MOSTLY_IQ3_XS": 3.5,
    "MOSTLY_IQ2_M": 2.7,
    "MOSTLY_IQ2_S": 2.5,
    "MOSTLY_IQ2_XS": 2.4,
    "MOSTLY_IQ2_XXS": 2.1,
    "MOSTLY_IQ1_M": 1.8,
    "MOSTLY_IQ1_S": 1.5,
    "MOSTLY_NVFP4": 4.0,
}


class _Reader:
    def __init__(self, fh: BinaryIO, wide: bool) -> None:
        self.fh = fh
        self.wide = wide  # GGUF v2+ uses 64-bit lengths

    def read(self, n: int) -> bytes:
        data = self.fh.read(n)
        if len(data) != n:
            raise ValueError("truncated GGUF")
        return data

    def u32(self) -> int:
        return struct.unpack("<I", self.read(4))[0]

    def u64(self) -> int:
        return struct.unpack("<Q", self.read(8))[0]

    def length(self) -> int:
        return self.u64() if self.wide else self.u32()

    def string(self) -> str:
        n = self.length()
        return self.read(n).decode("utf-8", "replace")

    def skip_value(self, kind: int) -> None:
        if kind in FIXED_SIZES:
            self.fh.seek(FIXED_SIZES[kind], os.SEEK_CUR)
        elif kind == TYPE_STRING:
            self.fh.seek(self.length(), os.SEEK_CUR)
        elif kind == TYPE_ARRAY:
            elem_kind = self.u32()
            count = self.length()
            for _ in range(count):
                self.skip_value(elem_kind)
        else:
            raise ValueError(f"unknown GGUF value type {kind}")

    def read_value(self, kind: int) -> Any:
        if kind in (TYPE_UINT8, TYPE_BOOL):
            return struct.unpack("<B", self.read(1))[0]
        if kind == TYPE_INT8:
            return struct.unpack("<b", self.read(1))[0]
        if kind == TYPE_UINT16:
            return struct.unpack("<H", self.read(2))[0]
        if kind == TYPE_INT16:
            return struct.unpack("<h", self.read(2))[0]
        if kind == TYPE_UINT32:
            return self.u32()
        if kind == TYPE_INT32:
            return struct.unpack("<i", self.read(4))[0]
        if kind == TYPE_FLOAT32:
            return struct.unpack("<f", self.read(4))[0]
        if kind == TYPE_UINT64:
            return self.u64()
        if kind == TYPE_INT64:
            return struct.unpack("<q", self.read(8))[0]
        if kind == TYPE_FLOAT64:
            return struct.unpack("<d", self.read(8))[0]
        if kind == TYPE_STRING:
            return self.string()
        if kind == TYPE_ARRAY:
            elem_kind = self.u32()
            count = self.length()
            return [self.read_value(elem_kind) for _ in range(count)]
        raise ValueError(f"unknown GGUF value type {kind}")


def read_metadata(path: str) -> dict[str, Any]:
    """Return model metadata from a GGUF file. Raises ValueError if not GGUF."""
    size = os.path.getsize(path)
    with open(path, "rb") as fh:
        reader = _Reader(fh, wide=False)
        if reader.read(4) != GGUF_MAGIC:
            raise ValueError("not a GGUF file (bad magic)")
        version = reader.u32()
        reader.wide = version >= 2
        tensor_count = reader.length()
        kv_count = reader.length()

        kv: dict[str, Any] = {}
        # Guard against a corrupt count sending us into the tensor blob. A header
        # that ends early is a truncated download, not a model with missing keys:
        # return a clear error rather than a profile full of None that the
        # planner would silently turn into a nonsense plan.
        read_entries = 0
        truncated = False
        for _ in range(min(kv_count, 100_000)):
            try:
                key = reader.string()
                kind = reader.u32()
                kv[key] = reader.read_value(kind)
                read_entries += 1
            except (ValueError, OSError):
                truncated = True
                break
        if truncated or read_entries < kv_count:
            raise ValueError(
                f"truncated GGUF header: read {read_entries} of {kv_count} "
                "metadata entries"
            )

    arch = kv.get("general.architecture", "unknown")
    if not isinstance(arch, str):
        arch = "unknown"

    def get(suffix: str, default: Any = None) -> Any:
        value = kv.get(f"{arch}.{suffix}", default)
        return value

    file_type_id = kv.get("general.file_type")
    file_type = FILE_TYPE_NAMES.get(file_type_id, f"UNKNOWN({file_type_id})") if isinstance(file_type_id, int) else "UNKNOWN"

    return {
        "path": path,
        "file_size": size,
        "file_size_gb": round(size / 1024**3, 3),
        "gguf_version": version,
        "architecture": arch,
        "name": kv.get("general.name"),
        "file_type_id": file_type_id,
        "file_type": file_type,
        "bits_per_weight": _BITS_PER_WEIGHT.get(file_type),
        "layers": get("block_count"),
        "embedding_length": get("embedding_length"),
        "context_length": get("context_length"),
        "head_count": get("attention.head_count"),
        "head_count_kv": get("attention.head_count_kv"),
        "feed_forward_length": get("feed_forward_length"),
        "expert_count": get("expert_count"),
        "expert_used_count": get("expert_used_count"),
        "tensor_count": tensor_count,
        "kv_count": kv_count,
    }


def _read_header(fh: BinaryIO) -> tuple[list[dict[str, Any]], int]:
    """Return (tensor index, byte offset of the tensor data section)."""
    reader = _Reader(fh, wide=False)
    if reader.read(4) != GGUF_MAGIC:
        raise ValueError("not a GGUF file (bad magic)")
    version = reader.u32()
    reader.wide = version >= 2
    tensor_count = reader.length()
    kv_count = reader.length()

    alignment = 32
    for _ in range(min(kv_count, 100_000)):
        key = reader.string()
        kind = reader.u32()
        if key == "general.alignment":
            alignment = int(reader.read_value(kind))
        else:
            try:
                reader.skip_value(kind)
            except (ValueError, OSError):
                break

    tensors = []
    for _ in range(min(tensor_count, 1_000_000)):
        name = reader.string()
        dims_count = reader.u32()
        dims = [reader.length() for _ in range(dims_count)]
        ggml_type = reader.u32()
        offset = reader.u64() if reader.wide else reader.u32()
        tensors.append({"name": name, "dims": dims, "type": ggml_type, "offset": offset})

    data_base = (fh.tell() + alignment - 1) // alignment * alignment
    return tensors, data_base


def read_tensor_index(path: str) -> list[dict[str, Any]]:
    """List every tensor in a GGUF file: name, shape, type and data offset.

    This is the engine's entry point into a model file - it says what exists and
    where, without touching the bulk data.
    """
    with open(path, "rb") as fh:
        tensors, _ = _read_header(fh)
        return tensors


def read_data_base(path: str) -> int:
    """Byte offset at which the tensor data section begins."""
    with open(path, "rb") as fh:
        return _read_header(fh)[1]


def read_tensor_f32(path: str, name: str) -> list[float]:
    """Read one F32 tensor's values by name."""
    with open(path, "rb") as fh:
        tensors, data_base = _read_header(fh)
        for tensor in tensors:
            if tensor["name"] != name:
                continue
            count = 1
            for dim in tensor["dims"]:
                count *= dim
            fh.seek(data_base + tensor["offset"])
            return list(struct.unpack(f"<{count}f", fh.read(4 * count)))
    raise KeyError(f"tensor not found: {name}")


if __name__ == "__main__":  # pragma: no cover
    import json
    import sys

    print(json.dumps(read_metadata(sys.argv[1]), indent=2))
