"""Regression tests for the planner correctness fixes.

Each test pins a bug that made a claim unreliable:

  * the ``-ngl`` block range was off by one on the host side;
  * a truncated GGUF produced a traceback, or worse a silent half-profile;
  * the bench report printed ``None`` / ``0.0`` for unmeasured paths;
  * ``_find_llama`` preferred a Windows ``.exe`` over a native binary;
  * the Vulkan probe let a software rasteriser win on ``apiVersion``;
  * the CUDA probe reported "unusable" because the binary could not be loaded,
    which is not the same as a binary reporting no device.
"""

from __future__ import annotations

import io
import os
import stat
import struct
import sys
import tempfile
import unittest
from unittest import mock

from neuroware import cli, functions, probe
from neuroware.bench import format_bench
from neuroware.gguf import read_metadata
from neuroware.tiers import compute_placement, format_placement

GB = 1024**3


def _profile(vram_gb: float, backends=("cuda",)) -> dict:
    return {
        "cpu": {"cores": 4, "threads": 8},
        "ram": {"total_gb": 64.0, "avail_gb": 60.0},
        "gpu": {
            "present": True,
            "backends": list(backends),
            "primary": {"name": "GPU", "vram_gb": vram_gb, "compute_capability": "8.6"},
        },
        "backends": {},
    }


def _model(layers: int = 24, per_layer_gb: float = 1.0) -> dict:
    """A model whose per-block estimate is exactly ``per_layer_gb`` GiB."""
    return {
        "path": "synthetic.gguf",
        "file_size": int(layers * per_layer_gb * GB / 0.9),
        "file_size_gb": round(layers * per_layer_gb / 0.9, 3),
        "layers": layers,
        "embedding_length": 2048,
        "head_count": 16,
        "head_count_kv": 4,
        "feed_forward_length": 8192,
    }


class TestOffloadRange(unittest.TestCase):
    """Ground truth measured with this box's llama.cpp on a 24-block model:

    -ngl 24 -> "offloaded 24/25 layers", layer 0 on CPU, layers 1-24 on CUDA
    -ngl 5  -> "offloaded 5/25 layers",  layers 20-24 on CUDA
    """

    def test_partial_offload_matches_llama_cpp(self):
        placement = compute_placement(_profile(5.35), _model(), kv_offload=False)
        self.assertEqual(placement["layers"]["gpu"], 5)
        self.assertEqual(placement["layers"]["gpu_range"], "20-24")
        # index 0 (the input layer) plus blocks 1..19
        self.assertEqual(placement["layers"]["cpu_range"], "0-19")

    def test_full_offload_starts_at_block_1(self):
        placement = compute_placement(_profile(100.0), _model(), kv_offload=False)
        self.assertEqual(placement["layers"]["gpu"], 24)
        self.assertEqual(placement["layers"]["gpu_range"], "1-24")
        self.assertIsNone(placement["layers"]["cpu_range"])

    def test_no_offload_still_lists_the_input_layer(self):
        placement = compute_placement(_profile(0.5), _model(), kv_offload=False)
        self.assertEqual(placement["layers"]["gpu"], 0)
        self.assertEqual(placement["layers"]["cpu_range"], "0-24")

    def test_format_labels_the_index_space(self):
        placement = compute_placement(_profile(5.35), _model(), kv_offload=False)
        text = format_placement(placement)
        self.assertIn("llama.cpp layers 20-24", text)
        self.assertIn("first 19 blocks on host", text)


def _write_gguf(path: str, kv: dict, version: int = 3, tensor_count: int = 0) -> None:
    wide = version >= 2
    with open(path, "wb") as fh:
        fh.write(b"GGUF")
        fh.write(struct.pack("<I", version))
        fh.write(struct.pack("<Q" if wide else "<I", tensor_count))
        fh.write(struct.pack("<Q" if wide else "<I", len(kv)))
        for key, (kind, value) in kv.items():
            raw = key.encode("utf-8")
            fh.write(struct.pack("<Q" if wide else "<I", len(raw)) + raw)
            fh.write(struct.pack("<I", kind))
            if kind == 8:
                encoded = value.encode("utf-8")
                fh.write(struct.pack("<Q" if wide else "<I", len(encoded)) + encoded)
            elif kind == 4:
                fh.write(struct.pack("<I", value))
            else:  # pragma: no cover - the helper only needs these two
                raise AssertionError(f"unsupported kind {kind}")


class TestTruncatedGGUF(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.path = os.path.join(self.tmp.name, "model.gguf")
        _write_gguf(
            self.path,
            {"general.architecture": (8, "llama"), "llama.block_count": (4, 24)},
        )
        with open(self.path, "rb") as fh:
            self.full = fh.read()

    def test_complete_header_still_reads(self):
        self.assertEqual(read_metadata(self.path)["layers"], 24)

    def test_truncated_header_raises_a_clear_error(self):
        # cut inside the first metadata entry, so the reader runs out mid-header
        with open(self.path, "wb") as fh:
            fh.write(self.full[:30])
        with self.assertRaisesRegex(ValueError, "truncated GGUF header"):
            read_metadata(self.path)

    def test_a_file_shorter_than_the_counts_is_still_rejected(self):
        with open(self.path, "wb") as fh:
            fh.write(self.full[:20])
        with self.assertRaises(ValueError):
            read_metadata(self.path)

    def test_cli_reports_the_error_instead_of_raising(self):
        with open(self.path, "wb") as fh:
            fh.write(self.full[:30])
        stderr = io.StringIO()
        with mock.patch("sys.stderr", stderr):
            self.assertIsNone(cli._read_model(self.path))
        self.assertIn("truncated GGUF header", stderr.getvalue())


class TestBenchFormat(unittest.TestCase):
    def test_absent_metrics_render_as_na(self):
        report = {
            "schema": "neuroware.bench/1",
            "paths": {
                "ram": {"available": True, "gb_s": None, "method": "m", "reason": None},
            },
            "host_gb_s": None,
            "best_raw_path": None,
            "best_raw_gb_s": None,
            "realistic_path": None,
            "realistic_gb_s": None,
            "bandwidth_ceiling": None,
            "verdict": "not enough measured paths to choose one",
            "note": ("the ceiling is bandwidth only. A copy reached n/a GB/s while the "
                     "Q4 GEMV that does real work reached n/a GB/s - plan against the "
                     "lower one."),
        }
        text = format_bench(report)
        self.assertIn("n/a", text)
        self.assertNotIn("None", text)
        self.assertNotIn("0.0 GB/s", text)


class TestFindLlama(unittest.TestCase):
    def test_prefers_a_binary_that_can_execute_here(self):
        native, foreign = (
            ("llama-cli", "llama-cli.exe")
            if sys.platform != "win32"
            else ("llama-cli.exe", "llama-cli")
        )
        with tempfile.TemporaryDirectory() as tmp:
            bin_dir = os.path.join(tmp, "bin")
            os.makedirs(bin_dir)
            for name in (foreign, native):
                with open(os.path.join(bin_dir, name), "w", encoding="utf-8"):
                    pass
            with mock.patch.dict(os.environ) as env:
                env.pop("NEUROWARE_LLAMA_BIN", None)
                found = cli._find_llama(root=tmp)
        self.assertEqual(os.path.basename(found), native)

    def test_env_override_wins(self):
        with mock.patch.dict(os.environ, {"NEUROWARE_LLAMA_BIN": "/opt/llama-cli"}):
            self.assertEqual(cli._find_llama(root="/nonexistent"), "/opt/llama-cli")


class TestVulkanDeviceChoice(unittest.TestCase):
    def test_software_rasteriser_never_wins(self):
        devices = [
            {"name": "llvmpipe (LLVM 19.1.7)", "api_version": "1.4.354", "device_type": 4},
            {"name": "Quadro GP100", "api_version": "1.3.278", "device_type": 2},
        ]
        self.assertEqual(probe._best_vulkan_device(devices)["name"], "Quadro GP100")

    def test_newest_real_gpu_wins(self):
        devices = [
            {"name": "old", "api_version": "1.2.0", "device_type": 2},
            {"name": "new", "api_version": "1.3.0", "device_type": 2},
        ]
        self.assertEqual(probe._best_vulkan_device(devices)["name"], "new")

    def test_no_devices(self):
        self.assertIsNone(probe._best_vulkan_device([]))


class TestCudaRuntimeProbe(unittest.TestCase):
    """The CUDA verdict must come from running a binary, not from guessing.

    A carried tree ships ``libllama.so``/``libggml-cuda.so`` beside the
    executable and no CUDA runtime at all, so a bare ``subprocess.run`` dies in
    the loader. That used to be indistinguishable from "no CUDA device", and the
    probe fell back to the sm_75 rule and called a machine with four working
    GPUs unusable.
    """

    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        functions._last_llama_error = None

    def _script(self, name: str, body: str) -> str:
        path = os.path.join(self.tmp.name, name)
        with open(path, "w", encoding="utf-8") as fh:
            fh.write(body)
        os.chmod(path, stat.S_IRWXU)
        return path

    @unittest.skipIf(sys.platform == "win32", "loader paths are a Unix mechanism")
    def test_the_binarys_own_directory_is_searched_first(self):
        binary = os.path.join(self.tmp.name, "llama-cli")
        with open(binary, "w", encoding="utf-8"):
            pass
        self.assertEqual(functions._loader_paths(binary)[0], self.tmp.name)

    @unittest.skipIf(sys.platform == "win32", "the fake binary is a shell script")
    def test_a_binary_that_cannot_load_reports_the_loaders_words(self):
        binary = self._script(
            "llama-cli",
            "#!/bin/sh\necho 'libcudart.so.12: cannot open shared object file' >&2\nexit 127\n",
        )
        self.assertEqual(functions._llama_list_devices(binary), [])
        self.assertIn("libcudart.so.12", functions.llama_runtime_error())

    @unittest.skipIf(sys.platform == "win32", "the fake binary is a shell script")
    def test_a_binary_that_runs_clears_the_error(self):
        binary = self._script(
            "llama-cli",
            "#!/bin/sh\necho 'CUDA0: NVIDIA TITAN X (Pascal) (12182 MiB, 12034 MiB free)'\n",
        )
        devices = functions._llama_list_devices(binary)
        self.assertEqual(devices[0]["backend"], "cuda")
        self.assertEqual(devices[0]["vram_mb"], 12182)
        self.assertIsNone(functions.llama_runtime_error())

    @unittest.skipIf(sys.platform == "win32", "the fake binary is a shell script")
    def test_cuda_functions_blames_the_binary_not_the_hardware(self):
        binary = self._script(
            "llama-cli",
            "#!/bin/sh\necho 'libcudart.so.12: cannot open shared object file' >&2\nexit 127\n",
        )
        gpu = {"gpus": [{"name": "GPU", "compute_capability": "6.1", "vram_gb": 12.0}]}
        with mock.patch.object(functions, "_find_llama_binary", return_value=binary):
            result = functions.cuda_functions(gpu)
        self.assertIn("could not run", result["reason"])
        self.assertIn("libcudart.so.12", result["reason"])
        self.assertIn(binary, result["reason"])
        # the sm_75 fallback is not presented as a measurement
        self.assertNotIn("sm_75 floor", result["reason"])


class TestTiersBackendConsistency(unittest.TestCase):
    """`tiers` and `plan` must not disagree about the backend.

    ``plan`` has always taken a ``neuroware.functions/1`` report; ``tiers`` did
    not. On a machine with a working CUDA runtime and a sub-sm_75 card, the two
    commands therefore reported different backends for the same model — cuda
    from ``plan``, vulkan from ``tiers`` — and the static rule the project
    documents as a mistake (docs/results-alternate-paths.md) won.
    """

    def test_tiers_prefers_the_measured_backend(self):
        profile = _profile(12.0)
        profile["gpu"]["backends"] = ["vulkan", "cpu"]      # what the hardware reports
        functions = {"recommended": {"path": "cuda"}}       # what the runtime measured
        placement = compute_placement(profile, _model(), kv_offload=False, functions=functions)
        self.assertEqual(placement["backend"], "cuda")

    def test_tiers_still_falls_back_to_the_static_order(self):
        profile = _profile(12.0)
        profile["gpu"]["backends"] = ["vulkan", "cpu"]
        placement = compute_placement(profile, _model(), kv_offload=False)
        self.assertEqual(placement["backend"], "vulkan")

    def test_a_measured_backend_only_wins_if_it_is_one(self):
        profile = _profile(12.0)
        profile["gpu"]["backends"] = ["vulkan", "cpu"]
        functions = {"recommended": {"path": "opengl"}}
        placement = compute_placement(profile, _model(), kv_offload=False, functions=functions)
        self.assertEqual(placement["backend"], "opengl")


class TestFreeVramBudget(unittest.TestCase):
    """Capacity is the FREE memory, not the card's total.

    A shared card can report 22 GB total while another process holds 18 GB of
    it. Planning against the total over-commits by exactly that amount and the
    launch then fails or swaps - which is what happened on this chassis.
    """

    def _busy(self, total: float = 22.0, free: float = 4.0) -> dict:
        p = _profile(total)
        p["gpu"]["primary"]["vram_free_gb"] = free
        return p

    def test_free_vram_limits_layers(self):
        full = compute_placement(_profile(22.0), _model(), kv_offload=False)
        busy = compute_placement(self._busy(22.0, 4.0), _model(), kv_offload=False)
        self.assertGreater(full["layers"]["gpu"], busy["layers"]["gpu"])
        # 4.00 free - 0.35 overhead => 3 blocks, where the old code planned 21
        self.assertEqual(busy["layers"]["gpu"], 3)

    def test_total_is_still_reported_as_the_ceiling(self):
        placement = compute_placement(self._busy(22.0, 4.0), _model(), kv_offload=False)
        self.assertEqual(placement["tiers"]["vram"]["total_gb"], 22.0)
        self.assertEqual(placement["tiers"]["vram"]["capacity_gb"], 4.0)

    def test_falls_back_to_total_when_free_is_unknown(self):
        placement = compute_placement(_profile(22.0), _model(), kv_offload=False)
        self.assertEqual(placement["tiers"]["vram"]["total_gb"], 22.0)
        self.assertGreater(placement["layers"]["gpu"], 3)

    def test_rationale_names_the_resident_memory(self):
        placement = compute_placement(self._busy(22.0, 4.0), _model(), kv_offload=False)
        self.assertTrue(
            any("4.00 GB free of 22.00 GB total" in r for r in placement["rationale"]),
            placement["rationale"],
        )

    def test_format_shows_card_total_when_it_differs(self):
        text = format_placement(compute_placement(self._busy(22.0, 4.0), _model(), kv_offload=False))
        self.assertIn("card total 22.0 GB", text)


class TestNvidiaSmiParsing(unittest.TestCase):
    """The parser must read free memory without dropping the legacy form."""

    def test_five_field_form_reads_free(self):
        from neuroware.linux_probe import _parse_nvidia_smi
        gpus = _parse_nvidia_smi("7.5,RTX 2080 Ti,22528,4105,550.163.01")
        self.assertEqual(gpus[0]["vram_mb"], 22528)
        self.assertEqual(gpus[0]["vram_free_mb"], 4105)
        self.assertEqual(gpus[0]["driver_version"], "550.163.01")

    def test_four_field_form_still_parses_without_free(self):
        from neuroware.linux_probe import _parse_nvidia_smi
        gpus = _parse_nvidia_smi("7.5,RTX 2080 Ti,22528,550.163.01")
        self.assertEqual(gpus[0]["vram_mb"], 22528)
        self.assertIsNone(gpus[0]["vram_free_mb"])
        self.assertEqual(gpus[0]["driver_version"], "550.163.01")


if __name__ == "__main__":  # pragma: no cover
    unittest.main()
