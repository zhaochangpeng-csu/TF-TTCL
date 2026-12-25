"""Unit tests for P0 audit helpers and P1/P2 counterfactual replay logic."""
from __future__ import annotations

import unittest

from core.multimodal.rule_memory import RuleEntry
from scripts.audit_confirmatory_full import (
    chartqa_pix2struct_relaxed,
    chartqa_relaxed_local,
    item_clustered_bootstrap_ci,
)
from scripts.run_fixed_candidate_replay import match_random_rules, stable_seed


class TestP0AndP1Helpers(unittest.TestCase):
    def test_stable_seed_is_position_and_arm_invariant(self) -> None:
        s1 = stable_seed("chartqa_42", "v2_student_1", 2, 1, 0)
        s2 = stable_seed("chartqa_42", "v2_student_1", 2, 1, 0)
        s3 = stable_seed("chartqa_43", "v2_student_1", 2, 1, 0)
        self.assertEqual(s1, s2)
        self.assertNotEqual(s1, s3)
        self.assertGreaterEqual(s1, 0)

    def test_chartqa_pix2struct_vs_local_percent_semantics(self) -> None:
        # Local strips %, so 50% == 50; Pix2Struct converts % to /100, so 50% == 0.5
        self.assertEqual(chartqa_relaxed_local("50%", "50"), 1.0)
        self.assertEqual(chartqa_pix2struct_relaxed("50%", "50"), 0.0)
        self.assertEqual(chartqa_pix2struct_relaxed("50%", "0.5"), 1.0)
        self.assertEqual(chartqa_pix2struct_relaxed("1,200", "1200"), 1.0)
        self.assertEqual(chartqa_pix2struct_relaxed("0", "0"), 1.0)
        self.assertEqual(chartqa_pix2struct_relaxed("0.01", "0"), 0.0)

    def test_item_clustered_bootstrap_aggregates_correctly(self) -> None:
        # 4 items, 2 models each; item0 (+1,+1), item1 (+1,+1), item2 (0,0), item3 (0,0) -> +50pp
        items = [
            ("i0", 1.0, 0.0), ("i0", 1.0, 0.0),
            ("i1", 1.0, 0.0), ("i1", 1.0, 0.0),
            ("i2", 1.0, 1.0), ("i2", 1.0, 1.0),
            ("i3", 0.0, 0.0), ("i3", 0.0, 0.0),
        ]
        res = item_clustered_bootstrap_ci(items, n_resamples=500, seed=42)
        self.assertEqual(res["n_clusters"], 4)
        self.assertEqual(res["n_pairs"], 8)
        self.assertAlmostEqual(res["mean_delta_pp"], 50.0, places=2)

    def test_match_random_rules_polarity_and_causality(self) -> None:
        def mk(rid: str, kind: str, idx: int, body: str) -> RuleEntry:
            return RuleEntry(
                rule_id=rid,
                kind=kind,
                sample_index=idx,
                text=f"适用条件：Test {idx}；规则：{body}",
                vector=(1.0, 0.0),
                source_role="teacher",
            )

        pool = [
            mk("positive_0", "positive", 0, "Short rule one."),
            mk("positive_1", "positive", 1, "Medium length visual check rule for charts."),
            mk("positive_2", "positive", 2, "Another medium length visual check rule here."),
            mk("negative_1", "negative", 1, "Avoid misreading adjacent bars."),
            mk("negative_2", "negative", 2, "Avoid swapping legend colors."),
        ]
        injected = [pool[1], pool[3]]
        chosen, meta = match_random_rules(injected, pool, sample_id="q_10", draw_idx=0)
        self.assertTrue(meta["complete_match"])
        self.assertEqual(meta["overlap_with_real"], 0)
        self.assertEqual([r.kind for r in chosen], ["positive", "negative"])
        self.assertNotIn("positive_1", [r.rule_id for r in chosen])
        self.assertNotIn("negative_1", [r.rule_id for r in chosen])


if __name__ == "__main__":
    unittest.main()
