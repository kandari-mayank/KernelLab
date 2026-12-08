import unittest
from pathlib import Path
import json

class RobustProtocolTests(unittest.TestCase):
    def test_shapes_are_new_and_disjoint(self):
        from robust_benchmark import SHAPES, MODEL
        from real_benchmark import FULL_SHAPES
        from inference_benchmark import TRAIN_SHAPES, TEST_SHAPES
        self.assertEqual(len(SHAPES),16)
        self.assertEqual(len(set(SHAPES)),16)
        prior=set(FULL_SHAPES+TRAIN_SHAPES+TEST_SHAPES+[(65,97,71),(33,67,49)])
        self.assertTrue(set(SHAPES).isdisjoint(prior))
        self.assertTrue(set(SHAPES).isdisjoint(map(tuple,json.loads(MODEL.read_text())['training_shapes'])))

    def test_complete_raw_trials(self):
        from robust_benchmark import SHAPES
        from inference_benchmark import BY_ID
        root=Path('robust_results')
        if not (root/'inference-2.json').exists():
            self.skipTest('Complete three hardware trials first')
        for trial in range(3):
            data=json.loads((root/f'gemm-{trial}.json').read_text())
            self.assertEqual({tuple(c['shape']) for c in data['cases']},set(SHAPES))
            for c in data['cases']:
                self.assertEqual(set(c['score_us']),set(BY_ID))
                self.assertEqual(len(c['policies']),6)
                for p in c['policies']:
                    budget=1 if p['policy']=='fixed' else 12 if p['policy']=='exhaustive' else 3
                    self.assertEqual(len({r['id'] for r in p['trials']}),budget)
                    self.assertEqual(p['selected'],min(p['trials'],key=lambda r:r['us'])['id'])
                    self.assertEqual(p['score_us'],c['score_us'][p['selected']])
                    self.assertGreater(p['tuning_ms'],0)
            for c in json.loads((root/f'inference-{trial}.json').read_text())['cases']:
                self.assertEqual(set(c['wall_us']),{'eager','compiled','kernellab','preallocated','graph'})
                for backend in c['wall_us']:
                    self.assertEqual(len(c['wall_us'][backend]),51)
                    self.assertGreater(min(c['wall_us'][backend]),0)
                    self.assertGreater(c['device_us'][backend],0)
