import hashlib
import json
from pathlib import Path
import unittest
import numpy as np
from final_evaluation import paired_ratio

class FinalAuditTests(unittest.TestCase):
    def test_pairing_counts_shapes_not_inner_samples(self):
        rows=[dict(shape=s,trial=t,policy=p,latency_us=v)
              for s in [(8,8,8),(16,16,16)] for t in range(3)
              for p,v in [('heuristic',2),('random-11',4),('random-29',4),('random-47',4)]]
        result=paired_ratio(rows,'heuristic')
        self.assertEqual(result['shapes'],2)
        self.assertAlmostEqual(result['random_over_predictive'],2)
        np.testing.assert_allclose(result['ci95'],[2,2])

    def test_saved_cpu_scores_and_gpu_model_hash(self):
        from cpu_experiment import rank,configs
        from cpu_backend import Backend
        from inference_benchmark import ranking
        model=json.loads(Path('inference_results/forest.json').read_text())
        model_hash=hashlib.sha256(Path('inference_results/forest.json').read_bytes()).hexdigest()
        for trial in range(3):
            cpu=json.loads(Path(f'cpu_results_final/trial-{trial}.json').read_text())
            training=[r for r in cpu['measurements'] if r['split']=='train' and r['kind']=='blocked']
            for r in cpu['comparisons']:
                score=next(s for s in cpu['measurements'] if s['shape']==r['shape'] and s['id']==r['selected'])
                self.assertEqual(r['latency_us'],score['latency_us'])
                if r['policy']=='heuristic':
                    self.assertEqual([c['id'] for c in r['trials']],[c['id'] for c in rank(r['shape'],training,configs(Backend()))[:3]])
            gpu=json.loads(Path(f'robust_results/gemm-{trial}.json').read_text())
            self.assertEqual(gpu['model_sha256'],model_hash)
            for c in gpu['cases']:
                predicted=next(r for r in c['policies'] if r['policy']=='forest')
                self.assertEqual([r['id'] for r in predicted['trials']],ranking(model,c['shape'],'transposed')[0][:3])

    def test_phase5_historical_preservation(self):
        from final_evaluation import historical_hashes
        self.assertEqual(historical_hashes(),json.loads(Path('final_results/historical_hashes.json').read_text()))

    def test_matched_graph_evidence(self):
        for trial in range(3):
            run=json.loads(Path(f'final_results/matched_graphs-{trial}.json').read_text())
            self.assertEqual({c['batch'] for c in run['cases']},{32,128})
            for c in run['cases']:
                self.assertTrue(c['correct'])
                for backend in ('pytorch','kernellab'):
                    self.assertEqual(len(c['wall_us'][backend]),101)
                    self.assertEqual(len(c['event_us'][backend]),21)
                    self.assertGreater(min(c['wall_us'][backend]),0)
