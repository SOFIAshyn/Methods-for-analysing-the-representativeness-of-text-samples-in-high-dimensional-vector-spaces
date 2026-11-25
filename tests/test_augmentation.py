"""Leakage, quota, MMD-objective, and provenance tests for reserve experiment."""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from augmentation.data import (  # noqa: E402
    norm_text, text_id, reserve_sample, deduplicate_embedded_pool,
)
from augmentation.gaps import (  # noqa: E402
    allocate_quotas, detect_underrepresented, crag_class_loo_distance_thresholds,
)
from augmentation.evaluation import HoldoutEvaluator, evaluate_variant  # noqa: E402
from augmentation.selection import (  # noqa: E402
    greedy_select_external,
    refine_selection_swaps,
    select_random_quota,
    select_by_strategy,
)
from augmentation.mmd import l2_normalize, median_heuristic, mmd2_biased, sqdist_unit  # noqa: E402


class AugmentationTests(unittest.TestCase):
    def test_text_normalization_id_is_stable_and_case_whitespace_insensitive(self):
        self.assertEqual(norm_text("  Hello\n WORLD "), norm_text("hello world"))
        self.assertEqual(text_id(" A  B "), text_id("a b"))

    def test_reserve_sample_is_disjoint_and_seed_reproducible(self):
        pool = [{"text_id": str(i), "query": f"q{i}"} for i in range(100)]
        chosen1 = reserve_sample(pool, 40, seed=7)
        chosen2 = reserve_sample(pool, 40, seed=7)
        self.assertEqual([r["text_id"] for r in chosen1], [r["text_id"] for r in chosen2])
        control, candidates = chosen1[:10], chosen1[10:]
        ids_c, ids_p = {r["text_id"] for r in control}, {r["text_id"] for r in candidates}
        self.assertTrue(ids_c.isdisjoint(ids_p))
        self.assertEqual((len(control), len(candidates)), (10, 30))

    def test_global_near_dedup_happens_before_roles_and_uses_crag_only(self):
        crag = np.asarray([[1.0, 0.0, 0.0]], dtype=np.float32)
        rows = [
            {"text_id": "exact-ish", "query": "near gold"},
            {"text_id": "reserve-a", "query": "first paraphrase"},
            {"text_id": "reserve-b", "query": "near-duplicate paraphrase"},
            {"text_id": "reserve-c", "query": "unrelated"},
        ]
        vectors = np.asarray([
            [0.999, 0.02, 0.0],
            [0.0, 1.0, 0.0],
            [0.01, 0.999, 0.0],
            [0.0, 0.0, 1.0],
        ], dtype=np.float32)
        kept, kept_vectors, excluded = deduplicate_embedded_pool(
            rows, vectors, crag, cosine_threshold=0.99
        )
        self.assertEqual([r["text_id"] for r in kept], ["reserve-a", "reserve-c"])
        self.assertEqual(kept_vectors.shape, (2, 3))
        self.assertEqual([r["reason"] for r in excluded],
                         ["near_duplicate_to_G", "near_duplicate_within_reserve"])

    def test_underrepresentation_uses_crag_and_analysis_only(self):
        rng = np.random.default_rng(4)
        base = l2_normalize(rng.normal(size=(50, 12)))
        far = l2_normalize(rng.normal(size=(80, 12)) + 3.0)
        G, U = [], []
        for x in base: G.append({"class":"A", "open_ai_embeddings":x})
        for x in far: U.append({"class":"A", "open_ai_embeddings":x})
        for x in base: G.append({"class":"B", "open_ai_embeddings":x})
        for x in base[:20]: U.append({"class":"B", "open_ai_embeddings":x})
        result = detect_underrepresented(G, U, crag_loo_p90=0.3, min_class_n=20,
                                         geometry_scope="all_crag")
        self.assertIn("A", result["underrepresented_classes"])
        self.assertNotIn("B", result["underrepresented_classes"])

    def test_quota_shares_follow_excess_not_equal_class_counts(self):
        gaps = {"quota_shares":{"A":0.75,"B":0.25}}
        self.assertEqual(allocate_quotas(gaps, 100, {"A":1000,"B":1000}), {"A":75,"B":25})
        capped = allocate_quotas(gaps, 100, {"A":10,"B":1000})
        self.assertEqual(sum(capped.values()),100)
        self.assertLessEqual(capped["A"],10)

    def test_greedy_picks_and_step_objectives_match_full_recomputation(self):
        rng=np.random.default_rng(5)
        G=l2_normalize(rng.normal(size=(20,12)))
        U=l2_normalize(rng.normal(size=(24,12)))
        P=l2_normalize(rng.normal(size=(18,12)))
        classes=["A"]*10+["B"]*8
        quota={"A":7,"B":5}
        sigma=median_heuristic(G,U)
        result=greedy_select_external(G,U,P,classes,quota,budget=5,lam=.7,sigma=sigma)
        selected=[]
        counts={"A":0,"B":0}
        quota_total=sum(quota.values())
        for step, record in enumerate(result["steps"], start=1):
            active=[c for c in quota if counts[c] < quota[c]]
            expected_class=max(active,key=lambda c:(quota[c]*step/quota_total-counts[c],quota[c],c))
            self.assertEqual(record["class"],expected_class)
            vals=[]
            for i,label in enumerate(classes):
                if label != expected_class or i in selected: continue
                A=np.vstack([G,P[selected],P[i:i+1]])
                mmd=mmd2_biased(A,U,sigma)
                q=sqdist_unit(U,A).min(axis=1).mean()/2.0
                vals.append((mmd+.7*q,i,mmd,q))
            _, expected_idx, expected_mmd, expected_q=min(vals)
            self.assertEqual(record["candidate_index"],expected_idx)
            self.assertAlmostEqual(record["mmd2_train"],expected_mmd,delta=1e-6)
            self.assertAlmostEqual(record["coverage_train"],expected_q,delta=1e-6)
            selected.append(expected_idx)
            counts[expected_class]+=1

    def test_normalized_objective_balances_relative_initial_changes(self):
        rng = np.random.default_rng(25)
        G = l2_normalize(rng.normal(size=(20, 8)))
        U = l2_normalize(rng.normal(size=(30, 8)))
        P = l2_normalize(rng.normal(size=(25, 8)))
        classes = ["A"] * 15 + ["B"] * 10
        quota = {"A": 3, "B": 2}
        result = greedy_select_external(G, U, P, classes, quota, 4,
                                        sigma=median_heuristic(G, U),
                                        objective_mode="normalized", alpha=0.5)
        self.assertEqual(result["objective_mode"], "normalized")
        self.assertEqual(result["alpha"], 0.5)
        self.assertTrue(np.isfinite(result["base_mmd2"]))
        self.assertGreater(result["base_coverage"], 0)
        self.assertEqual(len(result["indices"]), 4)

    def test_one_swap_refinement_preserves_budget_quotas_and_improves_objective(self):
        rng = np.random.default_rng(26)
        G = l2_normalize(rng.normal(size=(18, 8)))
        U = l2_normalize(np.vstack([rng.normal(size=(18, 8)),
                                    rng.normal(size=(18, 8)) + 1.5]))
        P = l2_normalize(np.vstack([rng.normal(size=(15, 8)),
                                    rng.normal(size=(15, 8)) + 1.5]))
        classes = ["A"] * 15 + ["B"] * 15
        sigma = median_heuristic(G, U)
        greedy = greedy_select_external(G, U, P, classes, {"A": 5, "B": 5}, 8,
                                        sigma=sigma, objective_mode="normalized", alpha=.5)
        refined = refine_selection_swaps(
            G, U, P, classes, greedy["indices"], sigma=sigma,
            objective_mode="normalized", alpha=.5,
            min_counts={"A": 2, "B": 2}, max_counts={"A": 6, "B": 6},
        )
        self.assertEqual(len(refined["indices"]), 8)
        self.assertGreaterEqual(refined["final"]["objective"], -1e-12)
        self.assertLessEqual(refined["final"]["objective"], refined["initial"]["objective"] + 1e-12)
        counts = {c: sum(classes[i] == c for i in refined["indices"]) for c in ("A", "B")}
        self.assertGreaterEqual(counts["A"], 2)
        self.assertGreaterEqual(counts["B"], 2)
        self.assertLessEqual(counts["A"], 6)
        self.assertLessEqual(counts["B"], 6)

    def test_global_fill_rejects_min_counts_exceeding_budget(self):
        rng = np.random.default_rng(29)
        G = l2_normalize(rng.normal(size=(16, 6)))
        U = l2_normalize(rng.normal(size=(20, 6)))
        P = l2_normalize(rng.normal(size=(40, 6)))
        # The selector enforces the floor feasibility contract; the caller
        # (common_clusters run) adapts mandatory seeding to the budget.
        classes = [f"gap_{i}" for i in range(25)] + ["other"] * 15
        quota = {c: 40 for c in set(classes)}
        with self.assertRaisesRegex(ValueError, "sum.min_counts. cannot exceed budget"):
            greedy_select_external(
                G, U, P, classes, quota=quota, budget=10,
                sigma=median_heuristic(G, U), objective_mode="normalized", alpha=.5,
                quota_mode="global", min_counts={f"gap_{i}": 1 for i in range(25)},
            )

    def test_global_fill_after_minimum_gap_cluster_coverage(self):
        rng = np.random.default_rng(28)
        G = l2_normalize(rng.normal(size=(16, 6)))
        U = l2_normalize(rng.normal(size=(20, 6)))
        P = l2_normalize(rng.normal(size=(12, 6)))
        classes = ["gap_a"] * 4 + ["gap_b"] * 4 + ["other"] * 4
        result = greedy_select_external(
            G, U, P, classes, quota={c: len(P) for c in set(classes)}, budget=9,
            sigma=median_heuristic(G, U), objective_mode="normalized", alpha=.5,
            quota_mode="global", min_counts={"gap_a": 2, "gap_b": 2},
        )
        counts = result["class_counts"]
        self.assertEqual(result["budget"], 9)
        self.assertGreaterEqual(counts["gap_a"], 2)
        self.assertGreaterEqual(counts["gap_b"], 2)
        # Remaining slots are globally selectable, not tied to class quota schedule.
        self.assertEqual(sum(counts.values()), 9)

    def test_normalized_objective_matches_explicit_initial_relative_formula(self):
        rng = np.random.default_rng(27)
        G = l2_normalize(rng.normal(size=(14, 7)))
        U = l2_normalize(rng.normal(size=(20, 7)))
        P = l2_normalize(rng.normal(size=(18, 7)))
        classes = ["A"] * 9 + ["B"] * 9
        quota = {"A": 5, "B": 5}
        sigma = median_heuristic(G, U)
        result = greedy_select_external(G, U, P, classes, quota, 2,
                                        sigma=sigma, objective_mode="normalized", alpha=.3)
        first = result["steps"][0]
        chosen = first["candidate_index"]
        augmented = np.vstack([G, P[chosen:chosen + 1]])
        d0 = mmd2_biased(G, U, sigma)
        q0 = sqdist_unit(U, G).min(axis=1).mean() / 2.0
        d1 = mmd2_biased(augmented, U, sigma)
        q1 = sqdist_unit(U, augmented).min(axis=1).mean() / 2.0
        expected = .3 * (d1 / d0) + .7 * (q1 / q0)
        self.assertAlmostEqual(first["objective"], expected, delta=1e-6)

    def test_random_eligible_honors_quota_and_has_independent_seed(self):
        classes=["A"]*80+["B"]*40
        quota={"A":60,"B":30}
        a=select_random_quota(classes,quota,40,"random_eligible",seed=1)
        b=select_random_quota(classes,quota,40,"random_eligible",seed=2)
        self.assertEqual(len(a["indices"]),40)
        self.assertEqual(a["class_counts"]["A"]+a["class_counts"]["B"],40)
        self.assertNotEqual(a["indices"],b["indices"])

    def test_random_pool_draws_from_all_classes_not_gap_subset(self):
        classes = ["A"] * 5 + ["B"] * 100
        quota = {"A": 5}
        result = select_by_strategy(
            np.empty((0, 1)), np.empty((0, 1)), np.empty((105, 1)),
            classes, quota, 20, "random_pool", sigma=1.0, seed=13,
        )
        self.assertEqual(len(result["indices"]), 20)
        self.assertIn("B", result["class_counts"])
        self.assertGreater(result["class_counts"]["B"], 0)

    def test_holdout_evaluator_uses_pool_local_indices_and_checks_ids(self):
        rng = np.random.default_rng(21)
        G = l2_normalize(rng.normal(size=(7, 5)))
        C = l2_normalize(rng.normal(size=(8, 5)))
        full = l2_normalize(rng.normal(size=(12, 5)))
        # The eligible pool is a non-contiguous slice of the full candidate pool.
        full_ids = [f"id-{i}" for i in range(len(full))]
        eligible_idx = np.array([1, 4, 9, 11])
        P = full[eligible_idx]
        eligible_ids = [full_ids[i] for i in eligible_idx]
        sigma = median_heuristic(G, C)
        eval_eligible = HoldoutEvaluator(G, P, C, sigma, [0.7, 1.0], candidate_ids=eligible_ids)
        eval_full = HoldoutEvaluator(G, full, C, sigma, [0.7, 1.0], candidate_ids=full_ids)

        selected_local = [1, 3]
        selected_ids = [eligible_ids[i] for i in selected_local]
        local_result = eval_eligible.evaluate_indices(selected_local, selected_ids=selected_ids)
        direct = evaluate_variant(G, P[selected_local], C, sigma, [0.7, 1.0])
        wrong_pool_result = eval_full.evaluate_indices(selected_local)
        self.assertEqual(local_result["selected_ids"], selected_ids)
        self.assertAlmostEqual(local_result["coverage_curve"]["fraction"][1],
                               direct["coverage_curve"]["fraction"][1])
        self.assertNotEqual(local_result["selected_ids"], wrong_pool_result["selected_ids"])
        with self.assertRaisesRegex(ValueError, "do not match"):
            eval_full.evaluate_indices(selected_local, selected_ids=selected_ids)

    def test_gap_rule_compares_each_class_to_its_own_crag_loo_threshold(self):
        rng = np.random.default_rng(24)
        G, U = [], []
        for cls, center, n_g, n_u in (("A", 0.0, 40, 100), ("B", 4.0, 40, 100)):
            g = l2_normalize(rng.normal(size=(n_g, 8)) + center)
            u = l2_normalize(rng.normal(size=(n_u, 8)) + center + 0.15)
            G.extend({"class": cls, "open_ai_embeddings": x.tolist()} for x in g)
            U.extend({"class": cls, "open_ai_embeddings": x.tolist()} for x in u)
        thresholds, _ = crag_class_loo_distance_thresholds(G, min_class_n=30)
        result = detect_underrepresented(G, U, thresholds, min_class_n=30,
                                         geometry_scope="same_class")
        evaluated = [row for row in result["class_results"] if row["status"] == "evaluated"]
        self.assertTrue(all(row["crag_loo_p90_threshold"] == thresholds[row["class"]]
                            for row in evaluated))

    def test_same_class_crag_loo_threshold_and_insufficient_status(self):
        rng = np.random.default_rng(22)
        rows = []
        for cls, count in (("A", 35), ("small", 8)):
            vectors = l2_normalize(rng.normal(size=(count, 6)))
            rows.extend({"class": cls, "open_ai_embeddings": x.tolist()} for x in vectors)
        thresholds, details = crag_class_loo_distance_thresholds(rows, min_class_n=30)
        self.assertIsNotNone(thresholds["A"])
        self.assertIsNone(thresholds["small"])
        self.assertEqual(details["classes"]["small"]["status"], "insufficient_data")

    def test_small_class_is_not_reported_as_no_gap(self):
        rng = np.random.default_rng(23)
        G = [{"class": "tiny", "open_ai_embeddings": v.tolist()}
             for v in l2_normalize(rng.normal(size=(8, 4)))]
        U = [{"class": "tiny", "open_ai_embeddings": v.tolist()}
             for v in l2_normalize(rng.normal(size=(40, 4)))]
        result = detect_underrepresented(G, U, {"tiny": None}, min_class_n=30)
        tiny = next(row for row in result["class_results"] if row["class"] == "tiny")
        self.assertIsNone(tiny["underrepresented"])
        self.assertEqual(tiny["status"], "insufficient_data")

    def test_control_not_accepted_by_gap_or_selection_api(self):
        import inspect
        from augmentation.gaps import detect_underrepresented
        self.assertNotIn("control", inspect.signature(detect_underrepresented).parameters)
        self.assertNotIn("control", inspect.signature(greedy_select_external).parameters)


if __name__ == "__main__":
    unittest.main(verbosity=2)
