"""Tests for shared-cluster augmentation experiment (no API/data access)."""
from __future__ import annotations
import sys, unittest
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
from augmentation.common_clusters import assign_centroids, detect_cluster_gaps
from augmentation.common_cluster_report import evaluate_zero_gold_cluster
from augmentation.gaps import allocate_quotas
from augmentation.evaluation import HoldoutEvaluator, evaluate_variant
from augmentation.mmd import l2_normalize, median_heuristic

class CommonClusterTests(unittest.TestCase):
    def test_joint_cluster_assignment_is_nearest_centroid(self):
        centers=np.asarray([[1.,0.],[0.,1.],[-1.,0.]])
        X=np.asarray([[.9,.1],[.1,.9],[-.8,.0],[0.,0.]])
        np.testing.assert_array_equal(assign_centroids(X,centers),np.asarray([0,1,2,0]))

    def test_gap_clusters_require_min_support_and_excess(self):
        g=np.asarray([0]*50+[1]*50+[2]*10)
        u=np.asarray([0]*20+[1]*70+[2]*20)
        out=detect_cluster_gaps(g,u,3,min_u=15,share_ratio=1.5,min_share_excess=.01)
        self.assertEqual(out['underrepresented_clusters'],[2])
        self.assertEqual(out['clusters'][2]['status'], 'gap')

    def test_cluster_quota_is_frequency_excess_weighted(self):
        gaps={'quota_shares':{'a':.8,'b':.2}}
        self.assertEqual(allocate_quotas(gaps,50,{'a':100,'b':100}),{'a':40,'b':10})

    def test_zero_gold_gap_coverage_uses_full_gold_and_local_additions(self):
        rng = np.random.default_rng(73)
        G = l2_normalize(rng.normal(size=(30, 8)))
        C_cluster = l2_normalize(rng.normal(size=(18, 8)) + 2.0)
        additions = C_cluster[:6]
        before = evaluate_zero_gold_cluster(G, C_cluster, np.empty((0, 8), dtype=np.float32), [0.5, 1.0, 1.5])
        after = evaluate_zero_gold_cluster(G, C_cluster, additions, [0.5, 1.0, 1.5])
        self.assertIsNone(before["mmd2_within_cluster"])
        self.assertEqual(before["n_gold_cluster"], 0)
        self.assertEqual(after["n_added_cluster"], 6)
        self.assertEqual(after["coverage_reference"], "all_CRAG_plus_selected_additions")
        self.assertLessEqual(after["mean_nearest_distance"], before["mean_nearest_distance"])
        self.assertLessEqual(after["p95_nearest_distance"], before["p95_nearest_distance"])

    def test_strategy_local_holdout_matches_direct_evaluation(self):
        rng=np.random.default_rng(71)
        G=l2_normalize(rng.normal(size=(18,10)))
        full=l2_normalize(rng.normal(size=(22,10)))
        gap_local=np.asarray([1,4,7,12,19])
        gap=full[gap_local]
        C=l2_normalize(rng.normal(size=(14,10)))
        sigma=median_heuristic(G,full)
        eps=[.7,1.,1.2]
        ef=HoldoutEvaluator(G,full,C,sigma,eps,candidate_ids=[f'f{i}' for i in range(len(full))])
        eg=HoldoutEvaluator(G,gap,C,sigma,eps,candidate_ids=[f'f{i}' for i in gap_local])
        local_ids=[1,3]
        ids=[gap_local[i] for i in local_ids]
        r=eg.evaluate_indices(local_ids,selected_ids=[f'f{i}' for i in ids])
        direct=evaluate_variant(G,full[ids],C,sigma,eps)
        self.assertAlmostEqual(r['mmd2_biased'],direct['mmd2_biased'],delta=1e-6)
        self.assertAlmostEqual(r['mean_nearest_dist'],direct['mean_nearest_dist'],delta=1e-6)
        self.assertAlmostEqual(ef.evaluate_indices(ids,selected_ids=[f'f{i}' for i in ids])['mmd2_biased'],direct['mmd2_biased'],delta=1e-6)
        with self.assertRaises(ValueError):
            ef.evaluate_indices(local_ids,selected_ids=[f'f{i}' for i in ids])

if __name__=='__main__': unittest.main(verbosity=2)
