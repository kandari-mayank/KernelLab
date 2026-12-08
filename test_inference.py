import unittest

from latency_forest import features, fit, predict, validate_folds


class ForestTests(unittest.TestCase):
    def setUp(self):
        self.rows = [dict(shape=(m,32,64), dtype='fp16', layout=layout, bm=bm, bn=32, bk=32,
                          warps=4, stages=2, config_id=f'C{bm}', latency_us=float(m+bm))
                     for m in (16,32,64,128) for layout in ('row','transposed') for bm in (16,32)]

    def test_entire_shape_excluded_across_layouts(self):
        target = self.rows[0]['shape']
        def predictions():
            return [r['predicted_us'] for r in validate_folds(self.rows) if r['M'] == target[0]]
        original = predictions()
        for r in self.rows:
            if r['shape'] == target:
                r['latency_us'] *= 100
        self.assertEqual(original,predictions())

    def test_random_forest_is_seeded_and_uses_configuration(self):
        model = fit(self.rows, trees=8)
        self.assertEqual(model, fit(self.rows, trees=8))
        self.assertGreater(len(set(map(str, model))), 1)
        def vector(r):
            return features(r['shape'], r['dtype'], r['layout'], r)
        self.assertNotEqual(vector(self.rows[0]), vector(self.rows[2]))
        self.assertGreater(predict(model,vector(self.rows[-1])),predict(model,vector(self.rows[0])))


class InferenceGpuTests(unittest.TestCase):
    def test_fused_and_plain_partial_tiles(self):
        import torch
        if not torch.cuda.is_available():
            self.skipTest('CUDA unavailable')
        from real_benchmark import CONFIGS, launch
        from inference_benchmark import inputs, verify
        a,b = inputs((33,67,49),'transposed')
        bias = torch.linspace(-1,1,67,device=a.device,dtype=a.dtype)
        for cfg in (CONFIGS[0],CONFIGS[-1]):
            for fused in (False,True):
                eager = a@b
                accurate = a.double()@b.double()
                if fused:
                    eager = torch.nn.functional.linear(a,b.T,bias).relu()
                    accurate = (accurate+bias.double()).relu()
                out = torch.full_like(eager,float('nan'))
                launch(a,b,out,cfg,bias if fused else None)
                verify(out,eager,accurate.half())
                if fused:
                    self.assertTrue((out==0).any().item())
                    self.assertGreater(out.max().item(),0)


class SavedInferenceTests(unittest.TestCase):
    def test_hardware_results(self):
        import csv
        import json
        from pathlib import Path
        from statistics import median
        from inference_benchmark import BY_ID, TEST_SHAPES, TRAIN_SHAPES, ranking
        directory = Path(__file__).resolve().parent/'inference_results'
        if not (directory/'mlp.json').exists():
            self.skipTest('Run the inference experiment to verify measured artifacts')
        def data(name):
            return json.loads((directory/(name+'.json')).read_text())
        model = data('forest')
        self.assertEqual(set(map(tuple,model['training_shapes'])),set(TRAIN_SHAPES))
        self.assertTrue(set(TEST_SHAPES).isdisjoint(TRAIN_SHAPES))
        with (directory/'training.csv').open() as stream:
            rows = list(csv.DictReader(stream))
        expected = {(shape,layout,c) for shape in TRAIN_SHAPES for layout in ('row','transposed') for c in BY_ID}
        self.assertEqual(len(rows),len(expected))
        self.assertEqual(expected,{(tuple(int(r[d]) for d in 'MNK'),r['layout'],r['config_id']) for r in rows})
        cases = data('tuning')['cases']
        self.assertEqual([tuple(c['shape']) for c in cases],TEST_SHAPES)
        budgets = dict(fixed=1, random=3, forest=3, exhaustive=12)
        for case in cases:
            scores = case['score_latencies_us']
            self.assertEqual(set(scores),set(BY_ID))
            self.assertEqual(case['oracle'],min(scores,key=scores.get))
            self.assertEqual({s['strategy'] for s in case['strategies']},set(budgets))
            for s in case['strategies']:
                ids = [t['config_id'] for t in s['trials']]
                self.assertEqual(len(set(ids)),budgets[s['strategy']])
                self.assertEqual(len(ids),s['candidates'])
                self.assertEqual(s['selected'],min(s['trials'],key=lambda r:r['latency_us'])['config_id'])
                self.assertEqual(scores[s['selected']],s['score_us'])
                self.assertAlmostEqual(s['regret_pct'],100*(s['score_us']/min(scores.values())-1))
                self.assertGreater(s['tuning_wall_ms'],0)
                self.assertGreaterEqual(s['worker_wall_ms'],s['tuning_wall_ms'])
                if s['strategy']=='forest':
                    ranked, estimates = ranking(model,case['shape'],case['layout'])
                    self.assertEqual(ids,ranked[:3])
                    self.assertEqual(s['predicted_us'],estimates)
        for r in data('fusion')['cases']:
            self.assertEqual({c['config_id'] for c in r['checks']},set(BY_ID))
            self.assertTrue(all(r[k]>0 for k in ('fused_us','unfused_us','torch_us')))
        for case in data('mlp')['cases']:
            self.assertGreater(case['optimization_wall_ms'],0)
            for layer in case['layers']:
                self.assertEqual([t['config_id'] for t in layer['trials']],
                                 ranking(model,layer['shape'],'transposed')[0][:3])
            for backend in ('kernellab','pytorch'):
                self.assertEqual(len(case['wall_samples_us'][backend]),41)
                self.assertEqual(median(case['wall_samples_us'][backend]),case['end_to_end_us'][backend])
                self.assertGreater(case['device_us'][backend],0)
