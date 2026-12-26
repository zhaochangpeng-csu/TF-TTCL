"""Unit tests for Synthetic Decoy Calibration (SDC) and ACG+SC@10 competitor scaffold."""
from __future__ import annotations

import unittest

from core.multimodal.auto_policy import CalStats, select_auto_policy
from core.multimodal.sdc import compute_sdc_stats, select_sdc_policy


class TestSDC(unittest.TestCase):
    def test_sycophancy_89_percent_abstains_under_sdc(self) -> None:
        # Replicates Gemma-3-12B ScreenSpot: 89% acceptance on both matched & decoy pairs!
        # Naive F1 gives 0.942 >> 0.25 and FAILS to abstain; SDC MUST abstain!
        matches = [(0.35 + 0.002 * i, i % 9 != 0) for i in range(90)]
        decoys = [(0.15 + 0.001 * i, i % 9 != 0) for i in range(50)]
        stats = compute_sdc_stats(matches, decoys)
        self.assertGreater(stats.fpr_decoy, 0.80)
        self.assertLess(stats.youden_j, 0.10)
        dec = select_sdc_policy(stats)
        self.assertEqual(dec.regime, "sdc_sycophancy_abstain")
        self.assertEqual(dec.selected_fusion, "pool10_sc")
        self.assertTrue(dec.sycophancy_flagged)

    def test_zero_zero_degenerate_abstains_cleanly(self) -> None:
        # Replicates Qwen2.5-VL-3B ChartQA where cal_unan had 0/0 judgments!
        stats_u = compute_sdc_stats([], [])
        stats_h = compute_sdc_stats([(0.4, True)] * 10 + [(0.2, False)] * 10, [(0.1, False)] * 10)
        dec = select_sdc_policy(stats_u, stats_h)
        self.assertEqual(dec.regime, "sdc_degenerate_abstain")
        self.assertEqual(dec.selected_fusion, "pool10_sc")

    def test_low_cosine_discriminative_chartqa_stays_active(self) -> None:
        # Replicates Qwen2.5-VL-7B ChartQA: low embedding cosine range (0.10..0.28)
        # yet genuinely discriminative (high match accept on top sims, low decoy FPR).
        matches = [(0.24, True)] * 25 + [(0.18, False)] * 15
        decoys = [(0.11, False)] * 36 + [(0.12, True)] * 4  # fpr_decoy = 0.10
        stats = compute_sdc_stats(matches, decoys)
        self.assertAlmostEqual(stats.fpr_decoy, 0.10, places=3)
        self.assertGreater(stats.youden_j, 0.50)
        self.assertLess(stats.theta_sdc, 0.30)  # no hardcoded 0.30 false alarm!
        dec = select_sdc_policy(stats)
        self.assertEqual(dec.regime, "sdc_discriminative_unanimous")
        self.assertFalse(dec.sycophancy_flagged)

    def test_sharp_hard_unlocks_only_when_both_pass(self) -> None:
        u = compute_sdc_stats([(0.55, True)] * 20 + [(0.30, False)] * 10, [(0.20, False)] * 28 + [(0.22, True)] * 2)
        h = compute_sdc_stats([(0.60, True)] * 24 + [(0.35, False)] * 6, [(0.18, False)] * 27 + [(0.21, True)] * 3)
        dec = select_sdc_policy(u, h)
        self.assertEqual(dec.regime, "sdc_sharp_hard")
        self.assertEqual(dec.selected_write_scope, "hard_only")
        self.assertEqual(dec.selected_min_positive_support, 6)

    def test_multiskill_gated_j_unlocks_cleanly(self) -> None:
        # Replicates Qwen3-VL-8B SQA-New (4 skills): only 11/63 (~17.5%) all-candidate matches
        # pass V, yet 100% of candidates >= theta_sdc pass V while 0/59 decoys pass V!
        matches = [(0.45, True)] * 11 + [(0.20, False)] * 52
        decoys = [(0.15, False)] * 59
        stats = compute_sdc_stats(matches, decoys)
        self.assertLess(stats.youden_j, 0.20)  # raw unthresholded J is conservative
        self.assertAlmostEqual(stats.youden_j_gated, 1.0, places=3)  # gated J is 1.000!
        dec = select_sdc_policy(stats)
        self.assertEqual(dec.regime, "sdc_discriminative_unanimous")
        self.assertFalse(dec.sycophancy_flagged)

    def test_legacy_auto_policy_preserved(self) -> None:
        # Ensure backward compatibility of legacy tests
        u = CalStats(0.15, 0.98, 0.96, 96, 4, "/tmp/u.json", "a" * 64)
        h = CalStats(0.16, 0.90, 0.88, 88, 12, "/tmp/h.json", "b" * 64)
        dec = select_auto_policy(u, h)
        self.assertEqual(dec.regime, "regime_1_sycophancy_unanimous")


if __name__ == "__main__":
    unittest.main()
