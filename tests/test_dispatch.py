"""Tests for the dispatcher's decision logic."""

from __future__ import annotations

import unittest

from neuroware.dispatch import estimate_kv_gb, kv_bytes_per_token, plan


def cpu_only_profile(ram_total=32.0, ram_avail=25.0, cores=4):
    return {
        "os": {"system": "Test"},
        "cpu": {"name": "Test CPU", "cores": cores, "threads": cores * 2,
                "avx": True, "avx2": False, "fma": False, "avx512": False},
        "ram": {"total_gb": ram_total, "avail_gb": ram_avail, "load_percent": 20},
        "gpu": {"present": False, "gpus": [], "primary": None,
                "cuda_usable": False, "vulkan_usable": False,
                "backends": ["cpu"], "blockers": ["no GPU detected"]},
    }


def cuda_profile(vram_gb=8.0, cc="8.6", ram_total=32.0, ram_avail=25.0):
    return {
        "os": {"system": "Test"},
        "cpu": {"name": "Test CPU", "cores": 8, "threads": 16,
                "avx": True, "avx2": True, "fma": True, "avx512": False},
        "ram": {"total_gb": ram_total, "avail_gb": ram_avail, "load_percent": 20},
        "gpu": {"present": True,
                "gpus": [{"name": "Test GPU"}],
                "primary": {"name": "Test GPU", "vram_gb": vram_gb,
                            "compute_capability": cc, "compute_capability_source": "nvidia-smi"},
                "cuda_usable": True, "vulkan_usable": False,
                "backends": ["cuda", "cpu"], "blockers": []},
    }


def llama_70b(size_gb=40.0, layers=80, experts=0):
    return {
        "path": "model.gguf",
        "file_size": int(size_gb * 1024**3),
        "file_size_gb": size_gb,
        "architecture": "llama",
        "file_type": "MOSTLY_Q4_K_M",
        "bits_per_weight": 4.8,
        "layers": layers,
        "embedding_length": 4096,
        "context_length": 4096,
        "head_count": 32,
        "head_count_kv": 8,
        "expert_count": experts,
    }


class TestKV(unittest.TestCase):
    def test_kv_per_token_gqa(self):
        model = llama_70b()
        per_token = kv_bytes_per_token(model)
        # 2 (K,V) * 80 layers * 8 kv-heads * (4096/32=128) dims * 2 bytes
        self.assertEqual(per_token, 2 * 80 * 8 * 128 * 2)

    def test_kv_gb_scales_with_ctx(self):
        model = llama_70b()
        self.assertAlmostEqual(estimate_kv_gb(model, 2048), 2 * 80 * 8 * 128 * 2 * 2048 / 1024**3)
        self.assertAlmostEqual(estimate_kv_gb(model, 4096), 2 * estimate_kv_gb(model, 2048))


class TestBackendSelection(unittest.TestCase):
    def test_no_gpu_is_cpu(self):
        result = plan(cpu_only_profile(), llama_70b())
        self.assertEqual(result["backend"], "cpu")
        self.assertEqual(result["layers_on_gpu"], 0)
        self.assertIn("-ngl", result["args"])
        self.assertEqual(result["args"][result["args"].index("-ngl") + 1], "0")

    def test_cuda_preferred_when_usable(self):
        result = plan(cuda_profile(), llama_70b())
        self.assertEqual(result["backend"], "cuda")

    def test_vulkan_used_when_cuda_not(self):
        profile = cuda_profile()
        profile["gpu"]["cuda_usable"] = False
        profile["gpu"]["backends"] = ["vulkan", "cpu"]
        profile["gpu"]["vulkan_usable"] = True
        result = plan(profile, llama_70b())
        self.assertEqual(result["backend"], "vulkan")


class TestLayerSplit(unittest.TestCase):
    def test_partial_offload_on_8gb(self):
        result = plan(cuda_profile(vram_gb=8.0), llama_70b())
        self.assertGreater(result["layers_on_gpu"], 0)
        self.assertLess(result["layers_on_gpu"], 80)

    def test_more_vram_offloads_more_layers(self):
        small = plan(cuda_profile(vram_gb=8.0), llama_70b())
        large = plan(cuda_profile(vram_gb=24.0), llama_70b())
        self.assertGreater(large["layers_on_gpu"], small["layers_on_gpu"])

    def test_tiny_vram_offloads_nothing(self):
        result = plan(cuda_profile(vram_gb=1.0), llama_70b())
        self.assertEqual(result["layers_on_gpu"], 0)
        self.assertTrue(any("VRAM" in w for w in result["warnings"]))

    def test_no_kv_offload_increases_layer_budget(self):
        with_kv = plan(cuda_profile(vram_gb=8.0), llama_70b(), kv_offload=True)
        without = plan(cuda_profile(vram_gb=8.0), llama_70b(), kv_offload=False)
        self.assertGreaterEqual(without["layers_on_gpu"], with_kv["layers_on_gpu"])
        self.assertIn("--no-kv-offload", without["args"])


class TestWarningsAndOptions(unittest.TestCase):
    def test_ram_warning_when_model_too_big(self):
        result = plan(cpu_only_profile(ram_total=16.0, ram_avail=4.0), llama_70b())
        self.assertTrue(any("hard cap" in w for w in result["warnings"]))
        self.assertTrue(result["placement"]["needs_paging"])

    def test_moe_options(self):
        result = plan(cuda_profile(vram_gb=4.0), llama_70b(experts=64))
        flags = [opt["flag"] for opt in result["options"]]
        self.assertTrue(any(flag.startswith("--cpu-moe") for flag in flags))

    def test_threads_default_to_cores(self):
        result = plan(cpu_only_profile(cores=4), llama_70b())
        self.assertEqual(result["threads"], 4)

    def test_threads_clamped(self):
        result = plan(cpu_only_profile(cores=4), llama_70b(), threads=10_000)
        self.assertEqual(result["threads"], 64)


if __name__ == "__main__":
    unittest.main()
