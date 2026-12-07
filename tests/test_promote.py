"""Tests for the block-promotion evaluator."""

from __future__ import annotations

import unittest

from neuroware.promote import evaluate, format_evaluation

GB = 1024**3
EB = 10 * 1024**2  # per (layer, expert)
NLAYERS = 2


def vram(slots: int) -> float:
    """VRAM that fits ``slots`` experts in every layer."""
    return slots * EB * NLAYERS


def trace(skewed=True):
    """Two layers of four experts. Skewed: expert 0 dominates."""
    if skewed:
        return [[100.0, 5.0, 3.0, 2.0], [90.0, 6.0, 3.0, 1.0]]
    return [[25.0, 25.0, 25.0, 25.0], [25.0, 25.0, 25.0, 25.0]]


class TestPolicies(unittest.TestCase):
    def test_empty_trace_is_reported_not_raised(self):
        result = evaluate([], expert_bytes=1, non_expert_bytes=1, bw_ram=1,
                          bw_vram=1, expert_vram_bytes=1)
        self.assertIn("error", result)

    def test_vram_helps(self):
        baseline = evaluate(trace(), expert_bytes=EB, non_expert_bytes=0,
                            bw_ram=10.0, bw_vram=20.0, expert_vram_bytes=vram(0),
                            active_experts=2)
        with_vram = evaluate(trace(), expert_bytes=EB, non_expert_bytes=0,
                             bw_ram=10.0, bw_vram=20.0, expert_vram_bytes=vram(4),
                             active_experts=2)
        self.assertGreater(with_vram["speedup_top_k_vs_all_host"], 1.0)
        self.assertEqual(baseline["tokens_per_second"]["all_host"], baseline["tokens_per_second"]["top_k"])

    def test_selection_gain_shrinks_as_slots_fill(self):
        """The more slots you have, the less it matters which experts you pick."""
        scarce = evaluate(trace(), expert_bytes=EB, non_expert_bytes=0,
                          bw_ram=10.0, bw_vram=20.0, expert_vram_bytes=vram(1),
                          active_experts=1)
        plenty = evaluate(trace(), expert_bytes=EB, non_expert_bytes=0,
                          bw_ram=10.0, bw_vram=20.0, expert_vram_bytes=vram(3),
                          active_experts=1)
        self.assertGreater(plenty["speedup_top_k_vs_random_k"], 1.0)
        self.assertGreater(scarce["speedup_top_k_vs_random_k"],
                           plenty["speedup_top_k_vs_random_k"])

    def test_host_traffic_dilutes_the_selection_gain(self):
        """When non-expert weights dominate, picking winners matters less."""
        expert_bound = evaluate(trace(), expert_bytes=EB, non_expert_bytes=0,
                                bw_ram=10.0, bw_vram=20.0,
                                expert_vram_bytes=vram(1), active_experts=2)
        host_bound = evaluate(trace(), expert_bytes=EB, non_expert_bytes=100 * EB,
                              bw_ram=10.0, bw_vram=20.0,
                              expert_vram_bytes=vram(1), active_experts=2)
        self.assertGreater(expert_bound["speedup_top_k_vs_random_k"],
                           host_bound["speedup_top_k_vs_random_k"])

    def test_selection_matters_when_slots_are_scarce(self):
        """With a single slot, the hot expert is worth choosing."""
        result = evaluate(trace(), expert_bytes=EB, non_expert_bytes=0,
                          bw_ram=10.0, bw_vram=20.0,
                          expert_vram_bytes=vram(1), active_experts=1)
        self.assertEqual(result["experts_in_vram_per_layer"], 1)
        self.assertGreater(result["speedup_top_k_vs_random_k"], 1.3)

    def test_worst_k_is_slower_than_top_k(self):
        top = evaluate(trace(), expert_bytes=EB, non_expert_bytes=0,
                       bw_ram=10.0, bw_vram=20.0,
                       expert_vram_bytes=vram(1), active_experts=1)
        self.assertGreater(top["tokens_per_second"]["top_k"],
                           top["tokens_per_second"]["bottom_k"])

    def test_no_skew_means_no_selection_gain(self):
        flat = evaluate(trace(skewed=False), expert_bytes=EB, non_expert_bytes=0,
                        bw_ram=10.0, bw_vram=20.0,
                        expert_vram_bytes=vram(1), active_experts=1)
        self.assertAlmostEqual(flat["speedup_top_k_vs_random_k"], 1.0, places=3)

    def test_active_experts_scales_traffic(self):
        one = evaluate(trace(), expert_bytes=EB, non_expert_bytes=0,
                       bw_ram=10.0, bw_vram=10.0, expert_vram_bytes=vram(0),
                       active_experts=1)
        eight = evaluate(trace(), expert_bytes=EB, non_expert_bytes=0,
                        bw_ram=10.0, bw_vram=10.0, expert_vram_bytes=vram(0),
                        active_experts=8)
        self.assertAlmostEqual(eight["seconds_per_token"]["all_host"],
                               8 * one["seconds_per_token"]["all_host"], places=4)

    def test_format_renders(self):
        result = evaluate(trace(), expert_bytes=EB, non_expert_bytes=0,
                          bw_ram=10.0, bw_vram=20.0,
                          expert_vram_bytes=vram(2), active_experts=2)
        text = format_evaluation(result)
        for word in ("all host", "top-K", "random-K", "worst-K"):
            self.assertIn(word, text)


if __name__ == "__main__":
    unittest.main()
