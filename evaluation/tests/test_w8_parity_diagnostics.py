"""CPU regressions for failed-gate evidence and bounded numerical isolation."""
import importlib.util
import json
from pathlib import Path
import sys
import unittest
from unittest.mock import patch
from types import SimpleNamespace

import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from evaluation.protocols.w8_parity_diagnostics import (
    capture_decoder_samples, comparison_stats, compact_failure_summary, full_precision_reduction,
    diagnose_failure,
    logits_stats, native_logits_from_features, precision_settings,
    shadow_linear_record, shadow_packed_linears,
)
from evaluation.protocols.qat_w8_runtime import QATW8Linear
from evaluation.protocols.fastv_runtime import FastVConfig, StaticFastV
from evaluation.protocols.token_reduction_runtime import prepare_features
from evaluation.tests.test_fastv import tiny_model, image_inputs


class ParityDiagnosticsTests(unittest.TestCase):
    def test_failed_comparison_is_saved_before_assertion(self):
        spec = importlib.util.spec_from_file_location('gate_under_test', ROOT / 'evaluation/tests/check_fastv_w8.py')
        gate = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(gate)
        records = {}
        with self.assertRaises(AssertionError):
            gate.compare(torch.tensor([0., 1., 3.]), torch.tensor([0., 1., 2.]),
                rtol=.03, atol=.03, records=records, name='failing_logits')
        saved = records['failing_logits']
        self.assertFalse(saved['passed'])
        self.assertEqual(saved['mismatched_elements'], 1)
        self.assertEqual(saved['max_abs'], 1.)
        self.assertGreater(saved['normalized_rms'], 0)
        json.dumps(records, allow_nan=False)

    def test_metrics_near_zero_nonfinite_shapes_and_top1_are_distinct(self):
        actual, reference = torch.tensor([[.1, 2., 1.9]]), torch.tensor([[0., 2., 1.9]])
        record = logits_stats(actual, reference)
        self.assertFalse(record['passed'])
        self.assertTrue(record['top1_agrees'])  # Same answer cannot waive a failed numerical gate.
        self.assertEqual(record['actual_top_ids'][0], 1)
        for a, b in ((torch.tensor([float('nan')]), torch.zeros(1)),
                     (torch.ones(2), torch.ones(3))):
            item = comparison_stats(a, b, rtol=.03, atol=.03)
            self.assertFalse(item['passed'])
            json.dumps(item, allow_nan=False)

    def test_precision_diagnostic_restores_flags_on_exception(self):
        before = precision_settings()
        with self.assertRaisesRegex(RuntimeError, 'test'):
            with full_precision_reduction():
                current = precision_settings()
                self.assertFalse(current['allow_bf16_reduced_precision_reduction'])
                self.assertFalse(current['allow_fp16_reduced_precision_reduction'])
                raise RuntimeError('test')
        self.assertEqual(precision_settings(), before)

    @torch.inference_mode()
    def test_native_fixed_features_and_capture_hooks_match_static(self):
        model = tiny_model()
        features = prepare_features(model, image_inputs())
        layers = model.model.language_model.layers
        before = [len(layer._forward_hooks) for layer in layers]
        with capture_decoder_samples(model) as samples:
            native = native_logits_from_features(model, features)
        self.assertEqual(len(samples), 4)
        self.assertTrue(all(value.shape == (1, 3, 32) for value in samples.values()))
        self.assertEqual([len(layer._forward_hooks) for layer in layers], before)
        actual = StaticFastV(model, features, FastVConfig(1., 1)).forward()
        torch.testing.assert_close(actual, native, rtol=1e-5, atol=1e-6)
        with self.assertRaises(RuntimeError):
            with capture_decoder_samples(model):
                raise RuntimeError('forced failure')
        self.assertEqual([len(layer._forward_hooks) for layer in layers], before)

    def fixture(self):
        codes = torch.arange(-128, 128).reshape(2, 128).repeat(8, 1).to(torch.int8)
        scales = torch.full((16, 1), .03125)
        weight = (codes.float() * scales).bfloat16()
        packed = QATW8Linear(codes, scales, None, {'fused_calls': 0})
        inputs = torch.ones((3, 128), dtype=torch.bfloat16)
        return packed, inputs, weight

    @torch.inference_mode()
    def test_same_input_shadow_separates_weights_and_outputs(self):
        packed, inputs, weight = self.fixture()
        output = F.linear(inputs, weight)
        record = shadow_linear_record(packed, inputs, output, weight, None)
        self.assertTrue(record['weight_reconstruction']['passed'])
        self.assertTrue(record['packed_vs_native']['passed'])
        bad = shadow_linear_record(packed, inputs, output + 100, weight, None)
        self.assertTrue(bad['weight_reconstruction']['passed'])
        self.assertFalse(bad['packed_vs_native']['passed'])
        packed.qweight[0, 0] = 0
        corrupt = shadow_linear_record(packed, inputs, output, weight, None)
        self.assertFalse(corrupt['weight_reconstruction']['passed'])

    @torch.inference_mode()
    def test_shadow_hooks_are_scoped_and_do_not_create_runtime_fallback(self):
        packed, inputs, weight = self.fixture()
        model = torch.nn.Module()
        model.linear = packed
        sidecar = {'linear.weight': weight}
        with patch.object(QATW8Linear, 'forward', lambda module, x: F.linear(x, weight)):
            with shadow_packed_linears(model, sidecar) as records:
                model.linear(inputs)
            self.assertTrue(records['linear']['packed_vs_native']['passed'])
        self.assertEqual(len(packed._forward_hooks), 0)
        with self.assertRaisesRegex(RuntimeError, 'no fallback'):
            model.linear(inputs)

    @torch.inference_mode()
    def test_full_failed_gate_diagnosis_keeps_failure_and_removes_hooks(self):
        model = tiny_model()
        layer = model.model.language_model.layers[0]
        codes = torch.randint(-8, 8, (32, 32)).to(torch.int8)
        scales = torch.full((32, 1), 1 / 128.)
        weight = codes.float() * scales
        layer.self_attn.q_proj.weight.copy_(weight)
        features = prepare_features(model, image_inputs())
        with capture_decoder_samples(model) as reference_samples:
            reference = native_logits_from_features(model, features)
        from evaluation.protocols.fastv_runtime import fastv_greedy
        config = FastVConfig(1., 1)
        reference_tokens, _ = fastv_greedy(model, features, 8, set(), config, fixed=True)
        packed = QATW8Linear(codes, scales, None, {'fused_calls': 0}, group_size=32)
        layer.self_attn.q_proj = packed
        name = 'model.language_model.layers.0.self_attn.q_proj'
        stages = []
        progress = SimpleNamespace(event=lambda stage, **kw: stages.append(stage))
        with patch.object(QATW8Linear, 'forward', lambda module, x: F.linear(x, weight) + .1):
            static = StaticFastV(model, features, config).forward()
            report = diagnose_failure(model, {name + '.weight': weight}, features, features,
                reference, reference, reference_samples, static, reference_tokens, config, progress)
        self.assertTrue(report['gate_remains_failed'])
        self.assertIn(name, report['failed_shadow_linears'])
        self.assertEqual(report['nonexact_cuda_weights'], [])
        self.assertTrue(report['features_after_device_roundtrip']['embeddings']['passed'])
        self.assertIn('parity_greedy_diagnostic', stages)
        self.assertEqual(len(packed._forward_hooks), 0)
        self.assertTrue(all(len(item._forward_hooks) == 0 for item in model.model.language_model.layers))
        json.dumps(report, allow_nan=False)
        summary = compact_failure_summary({'status': 'running', 'parity_diagnostics': report})
        self.assertEqual(summary['status'], 'failed')
        self.assertEqual(summary['checked_linears'], 1)
        self.assertIn(name, summary['worst_shadow_linears'])
        self.assertTrue(summary['gate_remains_failed'])
        json.dumps(summary, allow_nan=False)


if __name__ == '__main__':
    torch.set_num_threads(1)
    unittest.main()
