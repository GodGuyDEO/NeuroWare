"""Tests for the portable benchmark."""

from __future__ import annotations

import unittest
from unittest import mock

import neuroware.bench as bench
from neuroware.bench import format_bench


def _report(**overrides):
    report = {
        "schema": "neuroware.bench/1",
        "paths": {
            "ram": {"available": True, "gb_s": 10.0, "method": "m", "reason": None},
            "opengl_q4": {"available": True, "gb_s": 18.0, "method": "m", "reason": None},
        },
        "host_gb_s": 10.0,
        "best_raw_path": "opengl",
        "best_raw_gb_s": 30.0,
        "realistic_path": "opengl_q4",
        "realistic_gb_s": 18.0,
        "bandwidth_ceiling": 1.8,
        "verdict": "ok",
        "note": "n",
    }
    report.update(overrides)
    return report


class TestAggregation(unittest.TestCase):
    def test_realistic_path_is_the_q4_kernel(self):
        """A copy is not compute: the verdict must plan against the GEMV rate."""
        with mock.patch.object(bench, "ram_streaming_gb_s", return_value=(10.0, "m")), \
             mock.patch.object(bench, "disk_read_gb_s", return_value=(1.0, "m")), \
             mock.patch.object(bench, "vram_streaming_gb_s",
                               return_value={"available": True, "gb_s": 20.0, "method": "m"}), \
             mock.patch.object(bench, "path_opencl", return_value=bench._path(True, 22.0, "m")), \
             mock.patch.object(bench, "path_opengl", return_value=bench._path(True, 30.0, "m")), \
             mock.patch.object(bench, "path_opengl_q4", return_value=bench._path(True, 18.0, "m")):
            report = bench.run_bench()
        self.assertEqual(report["realistic_path"], "opengl_q4")
        self.assertEqual(report["realistic_gb_s"], 18.0)
        self.assertEqual(report["bandwidth_ceiling"], 1.8)

    def test_no_accelerator_faster_than_host(self):
        with mock.patch.object(bench, "ram_streaming_gb_s", return_value=(20.0, "m")), \
             mock.patch.object(bench, "disk_read_gb_s", return_value=(1.0, "m")), \
             mock.patch.object(bench, "vram_streaming_gb_s",
                               return_value={"available": False, "gb_s": None, "reason": "x"}), \
             mock.patch.object(bench, "path_opencl", return_value=bench._path(False, None, "m", "x")), \
             mock.patch.object(bench, "path_opengl", return_value=bench._path(False, None, "m", "x")), \
             mock.patch.object(bench, "path_opengl_q4", return_value=bench._path(False, None, "m", "x")):
            report = bench.run_bench()
        self.assertIsNone(report["realistic_gb_s"])
        self.assertIn("not enough", report["verdict"])

    def test_marginal_ceiling_is_not_worth_it(self):
        with mock.patch.object(bench, "ram_streaming_gb_s", return_value=(10.0, "m")), \
             mock.patch.object(bench, "disk_read_gb_s", return_value=(1.0, "m")), \
             mock.patch.object(bench, "vram_streaming_gb_s",
                               return_value={"available": False, "gb_s": None, "reason": "x"}), \
             mock.patch.object(bench, "path_opencl", return_value=bench._path(False, None, "m", "x")), \
             mock.patch.object(bench, "path_opengl", return_value=bench._path(False, None, "m", "x")), \
             mock.patch.object(bench, "path_opengl_q4", return_value=bench._path(True, 10.5, "m")):
            report = bench.run_bench()
        self.assertEqual(report["bandwidth_ceiling"], 1.05)
        self.assertIn("not worth", report["verdict"])


class TestFormat(unittest.TestCase):
    def test_renders_every_field(self):
        text = format_bench(_report())
        for word in ("host memory", "best raw path", "realistic path",
                     "bandwidth ceiling", "verdict", "ram", "opengl_q4"):
            self.assertIn(word, text)

    def test_reports_absent_paths_with_a_reason(self):
        report = _report()
        report["paths"]["opencl"] = {
            "available": False, "gb_s": None, "method": "OpenCL global read",
            "reason": "pyopencl not installed",
        }
        text = format_bench(report)
        self.assertIn("pyopencl not installed", text)


if __name__ == "__main__":
    unittest.main()
