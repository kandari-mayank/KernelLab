import io
import unittest
from contextlib import redirect_stderr

from analyze_results import evaluate


class HeldOutSelectionTests(unittest.TestCase):
    def setUp(self):
        # Artificial times only for regression tests. Training shapes prefer A, B, C.
        self.samples = {
            ('test GPU', 'fp16', size, size, size): {
                'config_latencies': {'A': 2, 'B': 3, 'C': 4, 'C04': 5}, 'torch_us': 2
            }
            for size in (32, 64, 128, 256)
        }
        self.target = ('test GPU', 'fp16', 32, 32, 32)

    def target_result(self):
        rows = evaluate(self.samples, 3, 'C04')
        return next((r for r in rows if r['M'] == 32 and r['device'] == 'test GPU'
                     and r['precision'] == 'fp16'), None)

    def test_only_replay_changes_when_held_out_measurements_change(self):
        first = self.target_result()
        self.samples[self.target] = {
            'config_latencies': {'A': 20, 'B': 15, 'C': 10, 'C04': 1}, 'torch_us': 1000
        }
        second = self.target_result()
        self.assertEqual(first['shortlist_configs'], second['shortlist_configs'])
        self.assertEqual((first['selected_config'], second['selected_config']), ('A', 'C'))
        self.assertEqual((second['selected_us'], second['fixed_us'], second['oracle_us']), (10, 1, 1))
        self.assertEqual((second['fixed_candidates'], second['shortlisted'], second['total_candidates']), (1, 3, 4))

    def test_missing_shortlisted_or_fixed_measurement_is_reported(self):
        for missing in ('A', 'C04'):
            with self.subTest(missing=missing):
                latencies = self.samples[self.target]['config_latencies']
                value = latencies.pop(missing)
                diagnostics = io.StringIO()
                with redirect_stderr(diagnostics):
                    self.assertIsNone(self.target_result())
                self.assertIn(f"missing ['{missing}']", diagnostics.getvalue())
                self.assertIn("frozen shortlist ['A', 'B', 'C']", diagnostics.getvalue())
                latencies[missing] = value

    def test_other_devices_and_precisions_do_not_train_the_fold(self):
        for device, precision in [('other GPU', 'fp16'), ('test GPU', 'fp32')]:
            for size in (32, 64, 128, 256):
                self.samples[device, precision, size, size, size] = {
                    'config_latencies': {'A': 50, 'B': 40, 'C': 30, 'C04': 1}, 'torch_us': 2
                }
        result = self.target_result()
        self.assertEqual(result['training_shapes'], 3)
        self.assertEqual(result['shortlist_configs'], 'A;B;C')


if __name__ == '__main__':
    unittest.main()
