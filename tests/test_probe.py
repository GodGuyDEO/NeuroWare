"""Smoke tests for the profiler. These run on the host, not in CI."""

from __future__ import annotations

import json
import unittest

from neuroware.probe import probe


class TestProbe(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.profile = probe()

    def test_schema_and_sections(self):
        self.assertEqual(self.profile["schema"], "neuroware.profile/2")
        for key in ("os", "cpu", "ram", "gpu", "backends"):
            self.assertIn(key, self.profile)
            self.assertIsInstance(self.profile[key], dict)

    def test_cpu_shape(self):
        cpu = self.profile["cpu"]
        self.assertTrue(cpu.get("name"))
        self.assertGreaterEqual(cpu.get("threads", 0), 1)
        self.assertIn("avx", cpu)

    def test_ram_positive(self):
        ram = self.profile["ram"]
        self.assertGreater(ram.get("total_gb", 0), 0)

    def test_gpu_shape(self):
        gpu = self.profile["gpu"]
        self.assertIn("backends", gpu)
        self.assertIn("cpu", gpu["backends"])
        self.assertIsInstance(gpu.get("blockers"), list)

    def test_json_serialisable(self):
        json.dumps(self.profile)

    def test_print(self):
        print(json.dumps(self.profile, indent=2))


if __name__ == "__main__":
    unittest.main()
