"""Smoke tests for runtime/backend enumeration."""

from __future__ import annotations

import json
import unittest

from neuroware.backends import backend_info


class TestBackends(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.info = backend_info()

    def test_schema(self):
        self.assertEqual(self.info["schema"], "neuroware.backends/1")

    def test_sections(self):
        for key in ("opencl", "directml", "metal", "runtimes"):
            self.assertIn(key, self.info)
            self.assertIsInstance(self.info[key], dict)

    def test_opencl_shape(self):
        opencl = self.info["opencl"]
        self.assertIn("present", opencl)
        if opencl.get("present"):
            for platform in opencl.get("platforms", []):
                self.assertIn("name", platform)
                for device in platform.get("devices", []):
                    self.assertIn("name", device)
                    self.assertIn("type", device)
                    self.assertIn("device_version", device)

    def test_runtimes_shape(self):
        runtimes = self.info["runtimes"]
        self.assertIn("packages", runtimes)
        self.assertIsInstance(runtimes["packages"], dict)
        for module in ("onnxruntime", "torch", "tinygrad", "executorch", "llama_cpp"):
            self.assertIn(module, runtimes["packages"])

    def test_json_serialisable(self):
        json.dumps(self.info)

    def test_print(self):
        print(json.dumps(self.info, indent=2))


if __name__ == "__main__":
    unittest.main()
