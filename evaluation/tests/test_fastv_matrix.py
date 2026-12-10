"""Plan/guard regression tests; no model, data, Torch or GPU needed."""
import json
from pathlib import Path
import subprocess
import sys
import unittest

ROOT = Path(__file__).resolve().parents[2]


class MatrixPlanTests(unittest.TestCase):
    def command(self, *extra):
        return subprocess.run([sys.executable, str(ROOT / 'evaluation/runners/run_token_reduction_matrix.py'),
            'plan', '--experiment', str(ROOT / 'experiments/qat_w8a16_fastv_576_seed42/experiment.json'),
            '--models', 'qat_w8', '--suites', 'mmstar', '--methods', 'fastv', '--retentions', '1,.5',
            '--attn', 'sdpa', *extra], capture_output=True, text=True)

    def test_plan_has_fresh_paired_w8_control_and_explicit_runtime(self):
        result = self.command('--fastv-score-layer', '1', '--w8-runtime', 'packed', '--smoke', '3')
        self.assertEqual(result.returncode, 0, result.stderr)
        plan = json.loads(result.stdout)
        self.assertEqual(plan['configurations'], [['baseline', 1.], ['fastv', .5]])
        self.assertEqual(plan['policy']['w8_runtime'], 'packed')
        self.assertEqual(plan['policy']['fastv_score_layer'], 1)
        self.assertEqual(plan['policy']['w8_gate_contract'], 'w8_fp32_oracle_v3_dtype_scope')
        self.assertFalse(plan['policy']['deployment_validated'])
        self.assertFalse(plan['policy']['w8_precision_policy']['allow_fp16'])
        self.assertTrue(plan['models']['qat_w8'].endswith('Qwen3-VL-2B-LoRA-QAT-W8A16'))

    def test_fp16_opt_in_is_frozen_in_matrix_policy(self):
        result = self.command('--fastv-score-layer', '1', '--w8-runtime', 'packed', '--allow-fp16')
        self.assertEqual(result.returncode, 0, result.stderr)
        policy = json.loads(result.stdout)['policy']['w8_precision_policy']
        self.assertTrue(policy['allow_fp16'])
        self.assertEqual(policy['synthetic_dtypes'], ['torch.float16', 'torch.bfloat16'])

    def test_dynamic_is_separate_explicit_uncached_method_with_shared_control(self):
        result = self.command('--methods', 'fastv,dynamic_fastv', '--fastv-score-layer', '1', '--w8-runtime', 'packed')
        self.assertEqual(result.returncode, 0, result.stderr)
        plan = json.loads(result.stdout)
        self.assertEqual(plan['configurations'], [['baseline', 1.], ['fastv', .5], ['dynamic_fastv', .5]])
        self.assertEqual(plan['policy']['dynamic_fastv_mode'], 'uncached_full_prefix')
        self.assertEqual(plan['policy']['fastv_score_layer'], 1)
        self.assertFalse(plan['policy']['w8_precision_policy']['allow_fp16'])
        for extra in ([], ['--fastv-score-layer', '1', '--w8-runtime', 'packed', '--suites', 'videomme']):
            self.assertNotEqual(self.command('--methods', 'dynamic_fastv', *extra).returncode, 0)

    def test_unsupported_or_implicit_fastv_configuration_fails(self):
        for extra in ([], ['--fastv-score-layer', '1'],
                ['--fastv-score-layer', '1', '--w8-runtime', 'packed', '--suites', 'videomme'],
                ['--fastv-score-layer', '-1', '--w8-runtime', 'packed']):
            result = self.command(*extra)
            self.assertNotEqual(result.returncode, 0)


if __name__ == '__main__':
    unittest.main()
