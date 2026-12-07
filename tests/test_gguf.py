"""Tests for the GGUF metadata reader."""

from __future__ import annotations

import os
import struct
import tempfile
import unittest

from neuroware.gguf import read_metadata


def _string_field(text: str, wide: bool) -> bytes:
    raw = text.encode("utf-8")
    return (struct.pack("<Q" if wide else "<I", len(raw))) + raw


def _payload(kind: int, value, wide: bool) -> bytes:
    if kind == 8:
        return _string_field(value, wide)
    if kind == 4:
        return struct.pack("<I", value)
    if kind == 5:
        return struct.pack("<i", value)
    if kind == 6:
        return struct.pack("<f", value)
    if kind == 7:
        return struct.pack("<B", 1 if value else 0)
    raise AssertionError(f"unsupported test type {kind}")


def build_gguf(path: str, kv: dict, version: int = 3, tensor_count: int = 0) -> None:
    wide = version >= 2
    with open(path, "wb") as fh:
        fh.write(b"GGUF")
        fh.write(struct.pack("<I", version))
        fh.write(struct.pack("<Q" if wide else "<I", tensor_count))
        fh.write(struct.pack("<Q" if wide else "<I", len(kv)))
        for key, (kind, value) in kv.items():
            fh.write(_string_field(key, wide))
            fh.write(struct.pack("<I", kind))
            fh.write(_payload(kind, value, wide))


class TestGGUF(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.path = os.path.join(self.tmp.name, "model.gguf")

    def _kv(self):
        return {
            "general.architecture": (8, "llama"),
            "general.name": (8, "test-7b"),
            "general.file_type": (4, 15),
            "llama.block_count": (4, 32),
            "llama.embedding_length": (4, 4096),
            "llama.context_length": (4, 4096),
            "llama.attention.head_count": (4, 32),
            "llama.attention.head_count_kv": (4, 8),
            "llama.feed_forward_length": (4, 11008),
            "llama.expert_count": (4, 0),
        }

    def test_reads_core_fields(self):
        build_gguf(self.path, self._kv())
        meta = read_metadata(self.path)
        self.assertEqual(meta["architecture"], "llama")
        self.assertEqual(meta["name"], "test-7b")
        self.assertEqual(meta["layers"], 32)
        self.assertEqual(meta["embedding_length"], 4096)
        self.assertEqual(meta["head_count"], 32)
        self.assertEqual(meta["head_count_kv"], 8)
        self.assertEqual(meta["file_type"], "MOSTLY_Q4_K_M")
        self.assertEqual(meta["bits_per_weight"], 4.8)
        self.assertEqual(meta["expert_count"], 0)

    def test_supports_v2_and_v3(self):
        for version in (2, 3):
            build_gguf(self.path, self._kv(), version=version)
            meta = read_metadata(self.path)
            self.assertEqual(meta["gguf_version"], version)
            self.assertEqual(meta["layers"], 32)

    def test_supports_v1_narrow_lengths(self):
        build_gguf(self.path, self._kv(), version=1)
        meta = read_metadata(self.path)
        self.assertEqual(meta["gguf_version"], 1)
        self.assertEqual(meta["layers"], 32)
        self.assertEqual(meta["architecture"], "llama")

    def test_skips_unknown_arrays(self):
        kv = self._kv()
        kv["general.some_list"] = (9, [1, 2, 3])
        # Arrays are stored as: type u32 + count + elements. The helper writes a
        # scalar payload, so build the array by hand here.
        wide = True
        with open(self.path, "wb") as fh:
            fh.write(b"GGUF")
            fh.write(struct.pack("<I", 3))
            fh.write(struct.pack("<Q", 0))
            fh.write(struct.pack("<Q", len(kv)))
            for key, (kind, value) in kv.items():
                fh.write(_string_field(key, wide))
                fh.write(struct.pack("<I", kind))
                if kind == 9:
                    fh.write(struct.pack("<I", 4))  # element type uint32
                    fh.write(struct.pack("<Q", len(value)))
                    for item in value:
                        fh.write(struct.pack("<I", item))
                else:
                    fh.write(_payload(kind, value, wide))
        meta = read_metadata(self.path)
        self.assertEqual(meta["layers"], 32)
        self.assertEqual(meta["architecture"], "llama")

    def test_file_type_mapping_matches_llama_cpp(self):
        # Values from LlamaFileType in llama.cpp's gguf-py/gguf/constants.py.
        for file_type, name, bpw in (
            (7, "MOSTLY_Q8_0", 8.0),
            (14, "MOSTLY_Q4_K_S", 4.5),
            (15, "MOSTLY_Q4_K_M", 4.8),
            (16, "MOSTLY_Q5_K_S", 5.0),
            (18, "MOSTLY_Q6_K", 6.5),
            (32, "MOSTLY_BF16", 16.0),
        ):
            kv = self._kv()
            kv["general.file_type"] = (4, file_type)
            build_gguf(self.path, kv)
            meta = read_metadata(self.path)
            self.assertEqual(meta["file_type"], name)
            self.assertEqual(meta["bits_per_weight"], bpw)

    def test_per_layer_head_count_kv_array(self):
        """lfm3 stores attention.head_count_kv as a per-layer array."""
        kv = self._kv()
        del kv["llama.attention.head_count_kv"]
        values = [0, 4, 0, 4]
        with open(self.path, "wb") as fh:
            fh.write(b"GGUF")
            fh.write(struct.pack("<I", 3))
            fh.write(struct.pack("<Q", 0))
            fh.write(struct.pack("<Q", len(kv) + 1))
            for key, (kind, value) in kv.items():
                fh.write(_string_field(key, True))
                fh.write(struct.pack("<I", kind))
                fh.write(_payload(kind, value, True))
            fh.write(_string_field("llama.attention.head_count_kv", True))
            fh.write(struct.pack("<I", 9))  # array
            fh.write(struct.pack("<I", 4))  # element type uint32
            fh.write(struct.pack("<Q", len(values)))
            for item in values:
                fh.write(struct.pack("<I", item))
        meta = read_metadata(self.path)
        self.assertEqual(meta["head_count_kv"], values)

    def test_rejects_non_gguf(self):
        with open(self.path, "wb") as fh:
            fh.write(b"NOTGGUF" + b"\x00" * 64)
        with self.assertRaises(ValueError):
            read_metadata(self.path)


if __name__ == "__main__":
    unittest.main()
