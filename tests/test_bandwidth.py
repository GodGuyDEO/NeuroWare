"""Tests for the bandwidth oracle."""

from __future__ import annotations

import os
import tempfile
import unittest

from neuroware.bandwidth import (
    disk_read_gb_s,
    format_bandwidth,
    measure_bandwidth,
    predict_decode_tps,
)


class TestPredictDecode(unittest.TestCase):
    def test_tokens_per_second_is_bandwidth_over_model_size(self):
        self.assertEqual(predict_decode_tps(1.0, 10.0), 10.0)
        self.assertEqual(predict_decode_tps(2.0, 10.0), 5.0)

    def test_unknown_bandwidth_predicts_nothing(self):
        self.assertIsNone(predict_decode_tps(1.0, None))
        self.assertIsNone(predict_decode_tps(0.0, 10.0))


class TestMeasure(unittest.TestCase):
    def test_report_has_a_schema_and_never_raises(self):
        report = measure_bandwidth(None, disk_size_gb=0.01)
        self.assertEqual(report["schema"], "neuroware.bandwidth/1")
        for tier in ("ram", "vram", "disk"):
            self.assertIn(tier, report)

    def test_unmeasurable_tier_reports_a_reason(self):
        report = measure_bandwidth(None, disk_size_gb=0.01)
        if report["ram"]["gb_s"] is None:
            self.assertTrue(report["ram"]["method"])

    def test_disk_read_of_a_real_file(self):
        with tempfile.NamedTemporaryFile(delete=False) as fh:
            fh.write(b"\0" * (4 * 1024 * 1024))
            path = fh.name
        self.addCleanup(os.unlink, path)
        value, method = disk_read_gb_s(path, size_gb=0.01)
        self.assertIsNotNone(value)
        self.assertGreater(value, 0)
        self.assertIn("sequential read", method)

    def test_format_renders_every_tier(self):
        text = format_bandwidth(measure_bandwidth(None, disk_size_gb=0.01))
        for word in ("ram", "vram", "disk"):
            self.assertIn(word, text)


if __name__ == "__main__":
    unittest.main()
