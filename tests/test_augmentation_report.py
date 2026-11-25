"""Tests for report builders and cached holdout evaluation."""
from __future__ import annotations
import json, sys, tempfile, unittest
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
from augmentation import report
from augmentation.evaluation import HoldoutEvaluator, evaluate_variant
from augmentation.mmd import l2_normalize, median_heuristic

class ReportAndEvaluationTests(unittest.TestCase):
    def test_cached_holdout_metrics_equal_direct_calculation(self):
        rng=np.random.default_rng(77)
        G=l2_normalize(rng.normal(size=(25,14)))
        P=l2_normalize(rng.normal(size=(40,14)))
        C=l2_normalize(rng.normal(size=(30,14)))
        eps=[.8,1.0,1.2,1.4]
        sigma=median_heuristic(G,C)
        evaluator=HoldoutEvaluator(G,P,C,sigma,eps)
        for ids in [[],[2],[1,4,8,19]]:
            direct=evaluate_variant(G,P[ids],C,sigma,eps)
            cached=evaluator.evaluate_indices(ids)
            for key in ['mmd2_biased','mean_nearest_dist','mean_nearest_squared_dist','p95_nearest_dist']:
                self.assertAlmostEqual(direct[key],cached[key],delta=1e-6,msg=f'{key}, ids={ids}')
            np.testing.assert_allclose(direct['coverage_curve']['fraction'],cached['coverage_curve']['fraction'],atol=1e-7)

    def test_report_writes_csv_png_and_latex_from_mock_results(self):
        eps=[.6,1.,1.2]
        def metric(mmd,cover):
            return {'mmd2_biased':mmd,'mean_nearest_dist':1.,'mean_nearest_squared_dist':1.1,
                    'p50_nearest_dist':.9,'p95_nearest_dist':1.2,
                    'coverage_curve':{'eps':eps,'fraction':cover},'coverage_scale':2.}
        base=metric(.5,[.1,.5,.8])
        group={'actual_budget':100,'baseline':base,'strategies':{
            'combined_J':metric(.4,[.2,.6,.9]),'mmd_only':metric(.35,[.1,.5,.82]),
            'coverage_only':metric(.42,[.3,.7,.95]),
            'random_pool':{'mmd2_biased':{'mean':.45,'std':.02,'p025':.4,'p975':.5},
              'mean_nearest_dist':{'mean':1.05,'std':.03},'p95_nearest_dist':{'mean':1.25,'std':.04},
              'coverage_curve':{'eps':eps,'fraction_mean':[.15,.55,.83],'fraction_std':[.02,.03,.04]}},
            'random_eligible':{'mmd2_biased':{'mean':.44,'std':.02},
              'mean_nearest_dist':{'mean':1.04,'std':.03},'p95_nearest_dist':{'mean':1.24,'std':.04},
              'coverage_curve':{'eps':eps,'fraction_mean':[.2,.6,.85],'fraction_std':[.02,.03,.04]}}},
            'selected':{'combined_J':{'candidate_indices':[1],'text_ids':['hash1'],'classes':['open']},
              'mmd_only':{'candidate_indices':[2],'text_ids':['hash2'],'classes':['open']},
              'coverage_only':{'candidate_indices':[3],'text_ids':['hash3'],'classes':['open']}},
            'paired_vs_random_pool':{'combined_J':{'random_pool':{
                'mmd2_biased':{'mean_delta_method_minus_random':-.05},
                'coverage_eps_1_2':{'mean_delta_method_minus_random':.07}}},
              'mmd_only':{'random_pool':{
                'mmd2_biased':{'mean_delta_method_minus_random':-.1},
                'coverage_eps_1_2':{'mean_delta_method_minus_random':-.01}}},
              'coverage_only':{'random_pool':{
                'mmd2_biased':{'mean_delta_method_minus_random':-.03},
                'coverage_eps_1_2':{'mean_delta_method_minus_random':.12}}}}}
        mock = {'meta': {'n_crag': 2706, 'actual_n_embed': 4000, 'control_n': 1000,
                      'candidate_n_after_dedup':2900,'candidate_n_eligible_classes':1800,
                      'underrepresented_classes':['open','geography_places'],'budgets':[100]},'budgets':[group]}
        with tempfile.TemporaryDirectory() as tmp:
            basepath=Path(tmp); prev=report.OUT; report.OUT=basepath
            (basepath/'results.json').write_text(json.dumps(mock))
            try:
                report.main(["--input-dir", str(basepath), "--output-dir", str(basepath)])
                self.assertTrue((basepath/'tables/results_by_budget.csv').exists())
                self.assertTrue((basepath/'figures/augmentation_metrics.png').exists())
                self.assertTrue((basepath/'latex/table_results.tex').exists())
                self.assertIn('CRAG only',(basepath/'latex/table_results.tex').read_text())
            finally: report.OUT=prev

if __name__=='__main__': unittest.main(verbosity=2)
