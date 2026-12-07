"""Tests for the memory-tier planner."""

from __future__ import annotations

import unittest

from neuroware.dispatch import plan
from neuroware.tiers import compute_placement, format_placement, kv_bytes, kv_bytes_per_token


def cpu_only_profile(ram_total=32.0, ram_avail=25.0):
    return {
        "os": {"system": "Test"},
        "cpu": {"name": "Test CPU", "cores": 4, "threads": 8},
        "ram": {"total_gb": ram_total, "avail_gb": ram_avail, "load_percent": 20},
        "gpu": {"present": False, "gpus": [], "primary": None,
                "backends": ["cpu"], "blockers": ["no GPU detected"]},
    }


def cuda_profile(vram_gb=8.0, ram_total=32.0, ram_avail=25.0):
    return {
        "os": {"system": "Test"},
        "cpu": {"name": "Test CPU", "cores": 8, "threads": 16},
        "ram": {"total_gb": ram_total, "avail_gb": ram_avail, "load_percent": 20},
        "gpu": {"present": True, "gpus": [{"name": "Test GPU"}],
                "primary": {"name": "Test GPU", "vram_gb": vram_gb,
                            "compute_capability": "8.6"},
                "backends": ["cuda", "cpu"], "blockers": []},
    }


def llama_70b(size_gb=40.0, layers=80):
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
    }


class TestRamPoolingScenario(unittest.TestCase):
    """The user's case: 140 GB of RAM, 8 GB of VRAM, 40 GB model."""

    def setUp(self):
        self.p = compute_placement(
            cuda_profile(vram_gb=8.0, ram_total=140.0, ram_avail=130.0),
            llama_70b(),
            ctx=4096,
        )

    def test_model_is_pooled_in_host_ram(self):
        # VRAM holds only a slice; the rest lives in host RAM, not on disk.
        self.assertGreater(self.p["layers"]["gpu"], 0)
        self.assertGreater(self.p["layers"]["cpu"], 0)
        self.assertTrue(self.p["resident"])
        self.assertEqual(self.p["paged_gb"], 0.0)
        self.assertEqual(self.p["tiers"]["disk"]["paged_gb"], 0.0)

    def test_host_tier_holds_the_majority_of_the_weights(self):
        self.assertGreater(self.p["weights"]["cpu_gb"], self.p["weights"]["gpu_gb"])
        self.assertAlmostEqual(
            self.p["weights"]["cpu_gb"] + self.p["weights"]["gpu_gb"],
            self.p["weights"]["total_gb"],
            places=1,
        )

    def test_bottleneck_is_the_host_blocks(self):
        self.assertEqual(self.p["bottleneck"], "cpu")
        self.assertIn("blocks stay on the host", self.p["bottleneck_detail"])

    def test_vram_holds_kv_and_a_block_slice(self):
        self.assertTrue(self.p["kv"]["on_gpu"])
        self.assertEqual(self.p["kv"]["location"], "vram")
        self.assertIn("KV cache", " ".join(self.p["tiers"]["vram"]["holds"]))
        self.assertIn("transformer blocks", " ".join(self.p["tiers"]["vram"]["holds"]))

    def test_last_blocks_are_the_ones_offloaded(self):
        layers = self.p["layers"]
        self.assertEqual(layers["gpu_range"], f"{layers['total'] + 1 - layers['gpu']}-{layers['total']}")
        self.assertEqual(layers["cpu"] + layers["gpu"], layers["total"])


class TestTierAccounting(unittest.TestCase):
    def test_cpu_only_plan_uses_no_vram(self):
        p = compute_placement(cpu_only_profile(ram_total=64.0, ram_avail=60.0), llama_70b())
        self.assertEqual(p["backend"], "cpu")
        self.assertEqual(p["layers"]["gpu"], 0)
        self.assertEqual(p["layers"]["cpu"], 80)
        self.assertEqual(p["kv"]["location"], "ram")
        self.assertEqual(p["bottleneck"], "cpu")
        self.assertEqual(p["tiers"]["vram"]["holds"], ["nothing - no accelerator"])

    def test_tiny_vram_offloads_nothing_and_warns(self):
        p = compute_placement(cuda_profile(vram_gb=1.0), llama_70b())
        self.assertEqual(p["layers"]["gpu"], 0)
        self.assertTrue(any("VRAM" in w for w in p["warnings"]))

    def test_kv_offload_frees_vram_for_more_blocks(self):
        with_kv = compute_placement(cuda_profile(vram_gb=8.0), llama_70b(), kv_offload=True)
        without = compute_placement(cuda_profile(vram_gb=8.0), llama_70b(), kv_offload=False)
        self.assertGreater(without["layers"]["gpu"], with_kv["layers"]["gpu"])
        self.assertEqual(without["kv"]["location"], "ram")

    def test_working_set_beyond_ram_pages_from_disk(self):
        p = compute_placement(
            cuda_profile(vram_gb=8.0, ram_total=16.0, ram_avail=8.0), llama_70b()
        )
        self.assertFalse(p["resident"])
        self.assertGreater(p["paged_gb"], 0.0)
        self.assertEqual(p["bottleneck"], "disk")
        self.assertTrue(p["mmap"])
        self.assertIn("page from disk", " ".join(p["warnings"]))

    def test_cap_is_75_percent_of_total_system_ram(self):
        p = compute_placement(
            cuda_profile(vram_gb=8.0, ram_total=64.0, ram_avail=60.0), llama_70b()
        )
        self.assertEqual(p["tiers"]["ram"]["cap_gb"], 48.0)
        self.assertEqual(p["tiers"]["ram"]["budget_gb"], 48.0)

    def test_budget_never_exceeds_the_cap(self):
        p = compute_placement(cuda_profile(ram_total=64.0, ram_avail=63.0), llama_70b())
        self.assertLessEqual(p["tiers"]["ram"]["budget_gb"], p["tiers"]["ram"]["cap_gb"])

    def test_budget_clamped_to_what_is_free(self):
        p = compute_placement(cuda_profile(ram_total=64.0, ram_avail=10.0), llama_70b())
        self.assertEqual(p["tiers"]["ram"]["budget_gb"], 10.0)

    def test_offload_declined_when_accelerator_is_slower(self):
        slow = {"ram": {"gb_s": 20.0}, "vram": {"gb_s": 10.0}}
        p = compute_placement(cuda_profile(vram_gb=8.0), llama_70b(), bandwidth=slow)
        self.assertFalse(p["offload_worthwhile"])
        self.assertEqual(p["layers"]["gpu"], 0)
        self.assertIn("declined", p["offload_note"])
        self.assertEqual(p["kv"]["location"], "ram")
        self.assertEqual(p["predicted"]["planned"], p["predicted"]["all_host"])

    def test_offload_proceeds_when_accelerator_is_faster(self):
        fast = {"ram": {"gb_s": 13.0}, "vram": {"gb_s": 22.0}}
        p = compute_placement(cuda_profile(vram_gb=8.0), llama_70b(), bandwidth=fast)
        self.assertTrue(p["offload_worthwhile"])
        self.assertGreater(p["layers"]["gpu"], 0)
        self.assertGreater(p["predicted"]["planned"], p["predicted"]["all_host"])

    def test_unmeasured_bandwidth_falls_back_to_capacity_only(self):
        p = compute_placement(cuda_profile(vram_gb=8.0), llama_70b())
        self.assertTrue(p["offload_worthwhile"])
        self.assertFalse(p["bandwidth"]["measured"])
        self.assertIn("unverified", p["offload_note"])

    def test_faster_accelerator_without_a_backend_is_flagged(self):
        profile = cpu_only_profile(ram_total=64.0, ram_avail=60.0)
        bw = {"ram": {"gb_s": 13.5}, "vram": {"gb_s": 22.6}}
        p = compute_placement(profile, llama_70b(), bandwidth=bw)
        self.assertEqual(p["backend"], "cpu")
        self.assertFalse(p["offload_worthwhile"])
        self.assertTrue(any("no supported backend" in w for w in p["warnings"]))

    def test_planned_prediction_reflects_the_split(self):
        fast = {"ram": {"gb_s": 10.0}, "vram": {"gb_s": 40.0}}
        p = compute_placement(cuda_profile(vram_gb=8.0), llama_70b(), bandwidth=fast)
        weights = p["weights"]
        expected = 1.0 / (weights["cpu_gb"] / 10.0 + weights["gpu_gb"] / 40.0)
        self.assertAlmostEqual(p["predicted"]["planned"], round(expected, 2), places=2)

    def test_bandwidth_from_the_profile_is_used(self):
        profile = cuda_profile(vram_gb=8.0)
        profile["bandwidth"] = {"ram": {"gb_s": 20.0}, "vram": {"gb_s": 10.0}}
        p = compute_placement(profile, llama_70b())
        self.assertFalse(p["offload_worthwhile"])

    def test_full_offload_is_limited_by_device_bandwidth(self):
        p = compute_placement(cuda_profile(vram_gb=80.0, ram_total=128.0, ram_avail=120.0),
                              llama_70b())
        self.assertEqual(p["layers"]["cpu"], 0)
        self.assertEqual(p["layers"]["gpu"], 80)
        self.assertEqual(p["bottleneck"], "vram")

    def test_unknown_layer_count_degrades_instead_of_raising(self):
        model = llama_70b()
        model["layers"] = 0
        p = compute_placement(cuda_profile(), model)
        self.assertEqual(p["layers"]["gpu"], 0)
        self.assertTrue(any("layer count" in w for w in p["warnings"]))


class TestKvAndFormat(unittest.TestCase):
    def test_kv_scales_with_context(self):
        model = llama_70b()
        self.assertEqual(kv_bytes(model, 4096), 2 * kv_bytes(model, 2048))

    def test_q8_kv_is_half_the_size_of_f16(self):
        model = llama_70b()
        self.assertEqual(kv_bytes(model, 2048, "q8_0"), kv_bytes(model, 2048, "f16") // 2)

    def test_per_layer_kv_head_array_uses_the_sum(self):
        """lfm3: 11 of 24 layers carry 4 KV heads, the rest carry none."""
        model = llama_70b()
        model["head_count_kv"] = [0, 4] * 12  # 24 entries, sum 48
        self.assertEqual(kv_bytes_per_token(model), 2 * 48 * 128 * 2)
        self.assertEqual(kv_bytes(model, 4096), 2 * 48 * 128 * 2 * 4096)

    def test_format_placement_renders_every_tier(self):
        p = compute_placement(cuda_profile(vram_gb=8.0, ram_total=140.0, ram_avail=130.0),
                              llama_70b())
        text = format_placement(p)
        for word in ("vram", "ram", "disk", "limited by"):
            self.assertIn(word, text)

    def test_plan_exposes_the_placement(self):
        result = plan(cuda_profile(vram_gb=8.0, ram_total=140.0, ram_avail=130.0), llama_70b())
        self.assertEqual(result["schema"], "neuroware.plan/2")
        self.assertEqual(result["placement"]["schema"], "neuroware.placement/1")
        self.assertEqual(result["layers_on_gpu"], result["placement"]["layers"]["gpu"])


if __name__ == "__main__":
    unittest.main()
