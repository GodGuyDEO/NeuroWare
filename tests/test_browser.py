import hashlib
import json
import os
import tempfile
import unittest

from neuroware.browser import (
    SCHEMA,
    STORAGE_SCHEMA,
    evaluate_model,
    format_browser,
    load_storage_bench,
)
from neuroware.gguf import read_metadata

REPO = "/home/dyad/NeuroWare"
BENCH = "/home/dyad/runs/storage_bench/20261212/summary.json"
MODEL = os.path.join(REPO, "models/qwen2.5-0.5b-instruct-q4_k_m.gguf")


def _bench(best_bw, *, measured=None, path="/models/test.gguf"):
    bench = {
        "schema": STORAGE_SCHEMA,
        "model": {
            "path": path,
            "file_size": 491400032,
            "tensor_bytes": 485452288,
            "tensor_count": 291,
        },
        "baseline": {
            "tok_s": 75.0,
            "batch": 1,
            "description": "test locked baseline",
        },
        "preregistered": {"margin": 1.2},
        "fingerprint": {
            "host": "synthetic test host",
            "model": {"sha256_source": "0" * 64},
        },
        "fingerprint_file": "/tmp/fingerprint.json",
        "overall_best_cold_real": {
            "run_id": "test-run",
            "drive": "p510",
            "mode": "direct",
            "jobs": 8,
            "rep": 0,
            "logical_BPS": best_bw,
            "device_BPS": best_bw * 1.0024,
            "latency_p50_us": 3000.0,
            "latency_p95_us": 9000.0,
            "burst_BPS": best_bw * 0.99,
            "sustained_BPS": best_bw * 1.001,
            "implied_tok_s_batch1": best_bw / 485452288,
        },
        "per_drive": {
            "p510": {
                "best_logical_BPS": best_bw,
                "implied_tok_s_batch1": best_bw / 485452288,
                "breakeven_batch": 75.0 * 485452288 / best_bw,
                "required_BPS_for_baseline": 75.0 * 485452288,
                "pass": best_bw >= 75.0 * 485452288,
                "reason": "synthetic test row",
            }
        },
        "breakeven_table": [
            {
                "batch": 1,
                "required_BPS": 75.0 * 485452288,
                "best_logical_BPS": best_bw,
                "pass": best_bw >= 75.0 * 485452288,
            }
        ],
    }
    if measured is not None:
        bench["measured_batched_path"] = measured
    return bench


def _model(path="/models/test.gguf", file_size=491400032, tensor_count=291):
    return {
        "path": path,
        "name": "test-model",
        "architecture": "qwen2",
        "file_type": "MOSTLY_Q4_K_M",
        "bits_per_weight": 4.5,
        "file_size": file_size,
        "file_size_gb": round(file_size / 1024**3, 3),
        "layers": 24,
        "tensor_count": tensor_count,
        "context_length": 32768,
        "head_count": 14,
        "head_count_kv": 2,
    }


class BrowserVerdictTests(unittest.TestCase):
    def test_not_viable_at_batch_1_and_breakeven(self):
        report = evaluate_model(_model(), _bench(2_861_773_151.857))
        verdict = report["verdict"]
        self.assertEqual(verdict["code"], "not_viable_batch1")
        self.assertEqual(verdict["label"], "NOT VIABLE AT BATCH 1")
        self.assertEqual(verdict["measured_option"], "resident/host")
        self.assertFalse(verdict["real_batched_path_measured"])
        self.assertEqual(report["storage"]["breakeven_batch_integer"], 13)
        self.assertAlmostEqual(report["storage"]["breakeven_batch"], 12.722504, places=5)
        self.assertEqual(report["resident_host"]["measured_tok_s"], 75.0)
        self.assertIn("36.409", report["verdict"]["reason"])
        self.assertIn("12.72", report["verdict"]["reason"])

    def test_theoretical_only_never_becomes_measured_viable(self):
        report = evaluate_model(_model(), _bench(60e9))
        verdict = report["verdict"]
        self.assertEqual(verdict["code"], "theoretical_only")
        self.assertEqual(verdict["label"], "THEORETICAL ONLY — NOT MEASURED")
        self.assertEqual(verdict["measured_option"], "resident/host")
        self.assertFalse(verdict["real_batched_path_measured"])
        self.assertTrue(report["storage"]["preregistered_pass"])
        self.assertEqual(report["storage"]["breakeven_batch_integer"], 1)

    def test_measured_batched_path_is_the_only_way_to_measured_viable(self):
        bench = _bench(
            2_861_773_151.857,
            measured={"tok_s": 80.0, "batch": 8, "description": "synthetic batched run"},
        )
        report = evaluate_model(_model(), bench)
        verdict = report["verdict"]
        self.assertEqual(verdict["code"], "measured_viable")
        self.assertEqual(verdict["label"], "MEASURED VIABLE (BATCHED PATH)")
        self.assertEqual(verdict["measured_option"], "storage (measured batched)")
        self.assertTrue(verdict["real_batched_path_measured"])

    def test_not_viable_batch1_uses_batch1_requirement(self):
        bench = _bench(5e9)
        bench["baseline"]["batch"] = 8
        report = evaluate_model(_model(), bench)
        verdict = report["verdict"]
        self.assertEqual(verdict["code"], "not_viable_batch1")
        self.assertAlmostEqual(
            report["storage"]["required_bw_for_batch1_gbs"], 36.408922, places=5
        )
        self.assertAlmostEqual(
            report["storage"]["required_bw_for_baseline_gbs"], 4.551115, places=5
        )
        self.assertIn("batch 1", verdict["reason"])
        self.assertIn("baseline batch 8", verdict["reason"])

    def test_verify_model_matches_second_path_by_sha(self):
        bench = _bench(2_861_773_151.857)
        bench["model"]["file_size"] = 4
        bench["model"]["tensor_count"] = 1
        bench["fingerprint"] = {
            "model": {"sha256_source": hashlib.sha256(b"same").hexdigest()}
        }
        with tempfile.TemporaryDirectory() as td:
            p1 = os.path.join(td, "bench.gguf")
            p2 = os.path.join(td, "model.gguf")
            for path in (p1, p2):
                with open(path, "wb") as fh:
                    fh.write(b"same")
            bench["model"]["path"] = p1
            report = evaluate_model(
                _model(path=p2, file_size=4, tensor_count=1),
                bench,
                verify_model=True,
            )
            self.assertTrue(report["model"]["matches_storage_bench"])
            self.assertIn("SHA-256", report["model"]["match_reason"])

    def test_model_mismatch_does_not_use_baseline(self):
        bench = _bench(2_861_773_151.857, path="/models/bench.gguf")
        report = evaluate_model(_model(path="/models/other.gguf", file_size=1000, tensor_count=5), bench)
        verdict = report["verdict"]
        self.assertEqual(verdict["code"], "model_mismatch")
        self.assertEqual(verdict["measured_option"], "resident/host")
        self.assertIsNone(report["resident_host"]["measured_tok_s"])
        self.assertTrue(report["warnings"])

    def test_model_mismatch_ignores_bench_measured_batched_path(self):
        bench = _bench(
            2_861_773_151.857,
            path="/models/bench.gguf",
            measured={"tok_s": 80.0, "batch": 8},
        )
        report = evaluate_model(_model(path="/models/other.gguf", file_size=1000, tensor_count=5), bench)
        verdict = report["verdict"]
        self.assertEqual(verdict["code"], "model_mismatch")
        self.assertFalse(verdict["real_batched_path_measured"])

    def test_format_is_decline_aware_and_has_no_stream_promise(self):
        report = evaluate_model(_model(), _bench(2_861_773_151.857))
        text = format_browser(report)
        self.assertIn("NOT VIABLE AT BATCH 1", text)
        self.assertIn("resident/host only", text)
        self.assertIn("theoretical, not measured", text)
        self.assertNotIn("stream", text.lower())
        self.assertIn("fingerprint", text)

    def test_report_carries_fingerprint_and_no_stream_language(self):
        report = evaluate_model(_model(), _bench(2_861_773_151.857))
        self.assertTrue(report["storage_bench"]["fingerprint"])
        self.assertEqual(
            report["storage_bench"]["fingerprint_file"], "/tmp/fingerprint.json"
        )
        self.assertNotIn("stream", json.dumps(report).lower())

    def test_load_rejects_wrong_schema(self):
        with tempfile.TemporaryDirectory() as td:
            bad = os.path.join(td, "not-a-bench.json")
            with open(bad, "w", encoding="utf-8") as fh:
                json.dump({"schema": "not-a-bench"}, fh)
            with self.assertRaises(ValueError):
                load_storage_bench(bad)

    @unittest.skipUnless(os.path.exists(BENCH) and os.path.exists(MODEL), "recorded 0.5B example absent")
    def test_recorded_05b_example(self):
        report = evaluate_model(read_metadata(MODEL), load_storage_bench(BENCH))
        verdict = report["verdict"]
        self.assertEqual(verdict["code"], "not_viable_batch1")
        self.assertEqual(report["storage"]["best_cold_real"]["drive"], "p510")
        self.assertAlmostEqual(report["storage"]["breakeven_batch"], 12.722504, places=5)
        self.assertEqual(report["resident_host"]["measured_tok_s"], 75.0)
        self.assertEqual(report["model"]["matches_storage_bench"], True)
        self.assertFalse(report["storage"]["stage1_proceed"])
        self.assertTrue(
            any("Stage 1 was not run" in item for item in report["rationale"])
        )
        self.assertEqual(SCHEMA, "neuroware.browser/1")


if __name__ == "__main__":
    unittest.main()