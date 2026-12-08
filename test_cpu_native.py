import unittest
import torch
from cpu_backend import Backend, BUILD

@unittest.skipUnless((BUILD/'libkernellab.so').exists(),'Build native backend first')
class NativeTests(unittest.TestCase):
    def test_shapes_tiles_threads_and_overwrite(self):
        backend=Backend()
        torch.manual_seed(43)
        for m,n,k in [(1,1,1),(33,67,49),(128,96,160),(256,256,256)]:
            a=torch.randn(m,k);b=torch.randn(k,n)
            ref=a.double()@b.double()
            for tile in (16,32,64,128):
                for t in (1,backend.max_threads):
                    for naive in (False,True):
                        out=torch.full((m,n),float('nan'))
                        backend.run(a,b,out,tile,t,naive)
                        torch.testing.assert_close(out.double(),ref,atol=5e-4,rtol=1e-4)

    def test_reject_invalid_and_alias(self):
        backend=Backend();a=torch.ones(4,4);b=torch.ones_like(a);out=torch.empty_like(a)
        for args in [(a,b,a,16,1),(a.T,b,out,16,1),(a,b,out,0,1),(a,b,out,16,backend.max_threads+1)]:
            with self.assertRaises(ValueError):backend.run(*args)

class CpuSelectorTests(unittest.TestCase):
    def test_disjoint_and_reject_test_training(self):
        from cpu_experiment import TRAIN,TEST,rank
        self.assertTrue(set(TRAIN).isdisjoint(TEST))
        candidates=[dict(id='a'),dict(id='b')]
        rows=[dict(shape=s,id=c['id'],latency_us=10+i) for s in TRAIN for i,c in enumerate(candidates)]
        self.assertEqual(rank(TEST[0],rows,candidates)[0]['id'],'a')
        with self.assertRaises(ValueError):rank(TEST[0],rows+[dict(shape=TEST[0])],candidates)

    def test_saved_results_and_preservation(self):
        import hashlib,json
        from pathlib import Path
        from cpu_experiment import TRAIN,TEST
        root=Path('cpu_results_final')
        if not (root/'trial-2.json').exists():self.skipTest('Run final CPU study first')
        for i in range(3):
            data=json.loads((root/f'trial-{i}.json').read_text())
            self.assertEqual(len(data['measurements']),14*21)
            for row in data['measurements']:
                self.assertTrue(row['correct']);self.assertGreater(row['latency_us'],0)
                self.assertEqual(len(row['samples_us']),7)
                self.assertIn(tuple(row['shape']),TRAIN if row['split']=='train' else TEST)
            for r in data['comparisons']:
                self.assertEqual(r['selected'],min(r['trials'],key=lambda x:x['latency_us'])['id'])
                self.assertEqual(r['candidates'],1 if r['policy']=='fixed' else 16 if r['policy']=='exhaustive' else 3)
        for path,digest in json.loads((root/'preserved_inputs.json').read_text()).items():
            self.assertEqual(hashlib.sha256(Path(path).read_bytes()).hexdigest(),digest)
