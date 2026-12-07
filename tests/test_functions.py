"""Tests for the compute-function enumeration (neuroware.functions/1).

The synthetic-profile tests are deterministic; the last class runs against the
host, like the profiler smoke tests.
"""

from __future__ import annotations

import unittest
from unittest import mock

from neuroware import functions
from neuroware.dispatch import _pick_backend


def linux_like_profile(**overrides):
    profile = {
        "schema": "neuroware.profile/2",
        "os": {"system": "Linux"},
        "cpu": {
            "name": "Test CPU", "cores": 4, "threads": 8,
            "avx": True, "avx2": False, "avx512": False, "fma": False,
            "source": "cpuinfo-flags",
        },
        "ram": {"total_gb": 32.0, "avail_gb": 20.0, "load_percent": 10},
        "gpu": {
            "present": True,
            "gpus": [
                {"index": 0, "name": "Test GPU", "compute_capability": "6.0",
                 "vram_mb": 16384, "driver_version": "1.0"},
            ],
            "vulkan": {
                "present": True, "usable": True, "instance_version": "1.2.0",
                "version": "1.3.0",
                "devices": [
                    {"index": 0, "name": "Test GPU", "api_version": "1.3.0",
                     "device_type": 2, "device_type_name": "DISCRETE_GPU",
                     "extension_count": 42,
                     "extensions": ["VK_KHR_shader_float16_int8", "VK_KHR_16bit_storage",
                                    "VK_KHR_8bit_storage"],
                     "features": {"storageBuffer16BitAccess": True},
                     "features_filled": False},
                ],
            },
            "primary": {"name": "Test GPU", "vram_gb": 16.0, "compute_capability": "6.0"},
            "backends": ["vulkan", "cpu"],
            "blockers": [],
        },
        "backends": {
            "opencl": {
                "present": True,
                "platforms": [
                    {"name": "Test Platform", "version": "OpenCL 1.2",
                     "devices": [
                         {"name": "Test GPU", "type": "GPU", "opencl_c_version": "OpenCL C 1.2",
                          "compute_units": 56, "global_mem_gb": 15.9,
                          "extensions": "cl_khr_fp64 cl_khr_int64_base_atomics"},
                     ],
                },
            ],
        },
        },
    }
    profile.update(overrides)
    return profile


class TestCpuFunctions(unittest.TestCase):
    def test_flags_come_from_the_profile(self):
        result = functions.cpu_functions({"avx": True, "avx2": True, "source": "cpuinfo-flags"})
        self.assertTrue(result["usable"])
        self.assertTrue(result["avx"])
        self.assertTrue(result["avx2"])
        self.assertEqual(result["source"], "cpuinfo-flags")

    def test_empty_profile_is_still_cpu(self):
        result = functions.cpu_functions(None)
        self.assertTrue(result["present"])
        self.assertTrue(result["usable"])
        self.assertFalse(result["avx"])


class TestCudaFunctions(unittest.TestCase):
    def test_no_runtime_falls_back_to_compute_capability(self):
        gpu = {"gpus": [{"name": "Old GPU", "compute_capability": "6.0", "vram_mb": 2048}]}
        with mock.patch.object(functions, "_find_llama_binary", return_value=None), \
             mock.patch.object(functions, "_llama_list_devices", return_value=[]):
            result = functions.cuda_functions(gpu)
        self.assertTrue(result["present"])
        self.assertFalse(result["usable"])
        self.assertIn("sm_75", result["reason"])
        self.assertEqual(result["source"], "compute-capability heuristic (no llama-cli --list-devices result)")

    def test_runtime_device_makes_an_old_card_usable(self):
        gpu = {"gpus": [{"name": "Old GPU", "compute_capability": "6.0", "vram_mb": 2048}]}
        runtime = [{"backend": "cuda", "index": 0, "name": "Old GPU", "vram_mb": 2048, "free_mb": 1024}]
        with mock.patch.object(functions, "_find_llama_binary", return_value="/bin/llama-cli"), \
             mock.patch.object(functions, "_llama_list_devices", return_value=runtime):
            result = functions.cuda_functions(gpu)
        self.assertTrue(result["usable"])
        self.assertEqual(result["source"], "llama-cli --list-devices")
        self.assertEqual(result["runtime_devices"], runtime)

    def test_vram_falls_back_to_mib(self):
        gpu = {"gpus": [{"name": "GPU", "compute_capability": "8.6", "vram_mb": 8192}]}
        with mock.patch.object(functions, "_find_llama_binary", return_value=None), \
             mock.patch.object(functions, "_llama_list_devices", return_value=[]):
            result = functions.cuda_functions(gpu)
        self.assertEqual(result["devices"][0]["vram_gb"], 8.0)

    def test_precision_is_labelled_as_inferred(self):
        gpu = {"gpus": [{"name": "GPU", "compute_capability": "7.5"}]}
        with mock.patch.object(functions, "_find_llama_binary", return_value=None), \
             mock.patch.object(functions, "_llama_list_devices", return_value=[]):
            result = functions.cuda_functions(gpu)
        precision = result["devices"][0]["precision"]
        self.assertTrue(precision["fp16"])
        self.assertTrue(precision["int8"])
        self.assertFalse(precision["bf16"])
        self.assertFalse(precision["fp8"])
        self.assertEqual(result["devices"][0]["precision_source"], "inferred-compute-capability")


class TestVulkanFunctions(unittest.TestCase):
    def test_software_rasterisers_are_not_accelerators(self):
        vulkan = {"present": True, "instance_version": "1.4.0", "devices": [
            {"index": 0, "name": "llvmpipe", "device_type": 4, "extensions": [],
             "features": {}, "features_filled": False},
        ]}
        result = functions.vulkan_functions(vulkan)
        self.assertFalse(result["usable"])
        self.assertEqual(result["devices"], [])

    def test_extension_string_infers_when_features2_is_unfilled(self):
        vulkan = {"present": True, "instance_version": "1.2.0", "devices": [
            {"index": 0, "name": "GPU", "api_version": "1.3.0", "device_type": 2,
             "extension_count": 3,
             "extensions": ["VK_KHR_shader_float16_int8", "VK_KHR_8bit_storage"],
             "features": {}, "features_filled": False},
        ]}
        result = functions.vulkan_functions(vulkan)
        device = result["devices"][0]
        self.assertTrue(device["functions"]["shader_float16"])
        self.assertTrue(device["functions"]["shader_int8"])
        self.assertTrue(device["functions"]["storage_8bit"])
        self.assertFalse(device["functions"]["storage_16bit"])
        self.assertEqual(device["feature_source"]["shader_float16"], "extension")
        self.assertFalse(result["notes"] == [])

    def test_extension_wins_over_a_disagreeing_features2(self):
        vulkan = {"present": True, "instance_version": "1.2.0", "devices": [
            {"index": 0, "name": "GPU", "api_version": "1.3.0", "device_type": 2,
             "extension_count": 1, "extensions": ["VK_KHR_shader_float16_int8"],
             "features": {"shaderFloat16": False}, "features_filled": True},
        ]}
        result = functions.vulkan_functions(vulkan)
        device = result["devices"][0]
        self.assertTrue(device["functions"]["shader_float16"])
        self.assertEqual(device["feature_source"]["shader_float16"], "extension")
        self.assertIn("shader_float16", device["disagreements"])

    def test_agreeing_sources_are_reported_as_such(self):
        vulkan = {"present": True, "instance_version": "1.2.0", "devices": [
            {"index": 0, "name": "GPU", "api_version": "1.3.0", "device_type": 2,
             "extension_count": 1, "extensions": ["VK_KHR_16bit_storage"],
             "features": {"storageBuffer16BitAccess": True}, "features_filled": True},
        ]}
        result = functions.vulkan_functions(vulkan)
        self.assertEqual(
            result["devices"][0]["feature_source"]["storage_16bit"], "features2+extension"
        )

    def test_below_1_2_is_unusable(self):
        vulkan = {"present": True, "instance_version": "1.1.0", "devices": [
            {"index": 0, "name": "GPU", "api_version": "1.1.0", "device_type": 2,
             "extensions": [], "features": {}, "features_filled": False},
        ]}
        result = functions.vulkan_functions(vulkan)
        self.assertFalse(result["usable"])
        self.assertIn("1.2", result["reason"])


class TestOpenCLFunctions(unittest.TestCase):
    def test_only_gpu_devices_count(self):
        backends = {"opencl": {"present": True, "platforms": [
            {"name": "P", "devices": [
                {"name": "CPU device", "type": "CPU", "extensions": "cl_khr_fp16"},
                {"name": "GPU device", "type": "GPU", "opencl_c_version": "OpenCL C 1.2",
                 "extensions": "cl_khr_fp16 cl_khr_fp64"},
            ]},
        ]}}
        result = functions.opencl_functions(backends)
        self.assertTrue(result["usable"])
        self.assertEqual(len(result["devices"]), 1)
        self.assertEqual(result["devices"][0]["name"], "GPU device")
        self.assertTrue(result["devices"][0]["functions"]["fp16"])

    def test_no_gpu_is_unusable(self):
        backends = {"opencl": {"present": False, "reason": "libOpenCL.so not found"}}
        result = functions.opencl_functions(backends)
        self.assertFalse(result["usable"])


class TestRecommendPaths(unittest.TestCase):
    def test_order_prefers_cuda_then_vulkan(self):
        report = {
            "cpu": {"usable": True},
            "cuda": {"usable": True, "reason": None},
            "vulkan": {"usable": True, "reason": None},
            "opencl": {"usable": False, "reason": "none"},
            "opengl": {"usable": True, "reason": None},
        }
        ranking = functions.recommend_paths(report)
        self.assertEqual(ranking["recommended"]["path"], "cuda")
        self.assertEqual(ranking["usable"], ["cuda", "vulkan", "opengl", "cpu"])

    def test_cpu_is_the_floor(self):
        report = {
            "cpu": {"usable": True},
            "cuda": {"usable": False, "reason": "no GPU"},
            "vulkan": {"usable": False, "reason": "no GPU"},
            "opencl": {"usable": False, "reason": "no GPU"},
            "opengl": {"usable": False, "reason": "no GL"},
        }
        ranking = functions.recommend_paths(report)
        self.assertEqual(ranking["recommended"]["path"], "cpu")
        self.assertEqual(ranking["usable"], ["cpu"])


class TestPickBackend(unittest.TestCase):
    def test_legacy_order_without_a_report(self):
        backend, backends = _pick_backend({"backends": ["vulkan", "cpu"]})
        self.assertEqual(backend, "vulkan")

    def test_report_overrides_the_legacy_order(self):
        functions_report = {
            "recommended": {"path": "opengl", "reason": "test"},
            "paths": [{"path": "opengl", "usable": True}, {"path": "cpu", "usable": True}],
            "usable": ["opengl", "cpu"],
        }
        backend, backends = _pick_backend({"backends": ["vulkan", "cpu"]}, functions_report)
        self.assertEqual(backend, "opengl")
        self.assertEqual(backends, ["opengl", "cpu"])


class TestFunctionsInfo(unittest.TestCase):
    def test_report_shape_from_a_synthetic_profile(self):
        profile = linux_like_profile()
        with mock.patch.object(functions, "_find_llama_binary", return_value=None), \
             mock.patch.object(functions, "_llama_list_devices", return_value=[]), \
             mock.patch.object(functions, "opengl_functions", return_value={
                 "present": True, "usable": True, "version": "4.6.0",
                 "functions": {"integer_textures": True, "shader_bit_ops": True},
                 "reason": None,
             }):
            report = functions.functions_info(profile)
        self.assertEqual(report["schema"], "neuroware.functions/1")
        self.assertEqual(report["recommended"]["path"], "vulkan")
        self.assertIn("vulkan", report["usable"])
        self.assertTrue(report["vulkan"]["devices"][0]["functions"]["shader_float16"])
        self.assertTrue(report["opencl"]["devices"][0]["functions"]["fp64"])
        self.assertEqual(report["opengl"]["functions"]["integer_textures"], True)

    def test_notes_are_deduplicated(self):
        profile = linux_like_profile()
        with mock.patch.object(functions, "_find_llama_binary", return_value=None), \
             mock.patch.object(functions, "_llama_list_devices", return_value=[]), \
             mock.patch.object(functions, "opengl_functions", return_value={
                 "present": False, "usable": False, "reason": "n/a"}):
            report = functions.functions_info(profile)
        self.assertEqual(len(report["notes"]), len(set(report["notes"])))


@unittest.skipIf(functions.sys.platform == "win32", "host smoke test runs on Linux")
class TestHostSmoke(unittest.TestCase):
    """Runs against the real host, like the profiler smoke tests."""

    @classmethod
    def setUpClass(cls):
        cls.report = functions.functions_info()

    def test_schema_and_sections(self):
        self.assertEqual(self.report["schema"], "neuroware.functions/1")
        for key in ("cpu", "cuda", "vulkan", "opencl", "opengl", "paths", "recommended"):
            self.assertIn(key, self.report)

    def test_cpu_is_always_the_floor(self):
        self.assertIn("cpu", self.report["usable"])

    def test_every_reported_path_is_usable(self):
        for entry in self.report["paths"]:
            if entry["path"] in self.report["usable"]:
                self.assertTrue(entry["usable"])

    def test_report_is_json_serialisable(self):
        import json

        json.dumps(self.report)


if __name__ == "__main__":  # pragma: no cover
    unittest.main()
