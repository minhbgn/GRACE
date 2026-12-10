"""CPU acceptance and precision regressions; CUDA arithmetic is never simulated as GPU evidence."""
import copy
import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace
import sys
import tempfile
import unittest
from unittest.mock import patch

import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from evaluation.protocols.qat_w8_runtime import QATW8Linear, validate_w8_gate
from evaluation.protocols.w8_gate_contract import (
    W8_GATE_CONTRACT, arithmetic_status, finalize_gate, gate_summary, precision_policy,
)
from evaluation.protocols.w8_parity_diagnostics import (
    audit_packed_linears, fp32_linear_reference, fp32_reference_precision, precision_settings,
)


def gate_module():
    spec = importlib.util.spec_from_file_location('gate_v2_under_test', ROOT / 'evaluation/tests/check_fastv_w8.py')
    gate = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(gate)
    return gate


class GateContractTests(unittest.TestCase):
    def test_oracle_uses_fp32_despite_autocast_and_restores_precision_on_error(self):
        x = torch.tensor([[1., 2., -3., .25]], dtype=torch.bfloat16)
        w = torch.tensor([[.5, -.25, 2., 8.]], dtype=torch.bfloat16)
        bias = torch.tensor([.03125], dtype=torch.bfloat16)
        before = precision_settings()
        with torch.autocast('cpu', dtype=torch.bfloat16):
            expected = F.linear(x.double(), w.double(), bias.double()).bfloat16()
            torch.testing.assert_close(fp32_linear_reference(x, w, bias), expected, rtol=0, atol=0)
            with fp32_reference_precision('cpu'):
                self.assertFalse(torch.is_autocast_enabled('cpu'))
                self.assertFalse(torch.backends.cuda.matmul.allow_tf32)
                self.assertEqual(torch.get_float32_matmul_precision(), 'highest')
            self.assertTrue(torch.is_autocast_enabled('cpu'))
        with self.assertRaisesRegex(RuntimeError, 'forced'):
            with fp32_reference_precision('cpu'):
                raise RuntimeError('forced')
        self.assertEqual(precision_settings(), before)
        with patch('evaluation.protocols.w8_parity_diagnostics.F.linear', side_effect=RuntimeError('oracle failure')):
            with self.assertRaisesRegex(RuntimeError, 'oracle failure'):
                fp32_linear_reference(x, w)
        self.assertEqual(precision_settings(), before)

    @torch.inference_mode()
    def test_all_invocations_preserved_and_decode_failure_cannot_be_overwritten(self):
        codes = torch.arange(-128, 128).reshape(2, 128).to(torch.int8)
        scales = torch.full((2, 1), .03125)
        weight = (codes.float() * scales).bfloat16()
        model = torch.nn.Module()
        model.linear = QATW8Linear(codes, scales, None, {'fused_calls': 0})
        sidecar = {'linear.weight': weight}
        count = 0
        def cpu_fixture(module, x):
            nonlocal count
            count += 1
            return F.linear(x, weight) + (100 if count == 2 else 0)
        with patch.object(QATW8Linear, 'forward', cpu_fixture):
            with audit_packed_linears(model, sidecar) as records:
                model.linear(torch.ones((1, 3, 128), dtype=torch.bfloat16))
                model.linear(torch.ones((1, 1, 128), dtype=torch.bfloat16))
                model.linear(torch.ones((1, 3, 128), dtype=torch.bfloat16))
        status = arithmetic_status(records, ['linear'], [{'passed': True, 'dtype': 'torch.bfloat16'}])
        self.assertEqual(status['status'], 'failed')
        self.assertEqual(status['checked_calls'], 3)
        self.assertTrue(records['linear'][0]['packed_vs_fp32']['passed'])
        self.assertFalse(records['linear'][1]['packed_vs_fp32']['passed'])
        self.assertTrue(records['linear'][2]['packed_vs_fp32']['passed'])
        self.assertEqual(len(model.linear._forward_hooks), 0)
        with self.assertRaises(RuntimeError):
            with audit_packed_linears(model, sidecar):
                raise RuntimeError('forced')
        self.assertEqual(len(model.linear._forward_hooks), 0)
        with self.assertRaisesRegex(RuntimeError, 'no fallback'):
            model.linear(torch.ones((1, 128), dtype=torch.bfloat16))

    def test_incomplete_coverage_missing_phase_and_kernel_failure_block_acceptance(self):
        calls = [{'phase': phase, 'weight_reconstruction': {'passed': True},
                  'packed_vs_fp32': {'passed': True, 'actual_dtype': 'torch.bfloat16'}} for phase in ('prefill', 'decode')]
        good = {'linear': calls}
        self.assertEqual(arithmetic_status(good, ['linear'], [{'passed': True, 'dtype': 'torch.bfloat16'}])['status'], 'passed')
        for records, names, kernels in (({}, ['linear'], [{'passed': True, 'dtype': 'torch.bfloat16'}]),
                (good, ['linear', 'missing'], [{'passed': True, 'dtype': 'torch.bfloat16'}]),
                ({'linear': calls[:1]}, ['linear'], [{'passed': True, 'dtype': 'torch.bfloat16'}]),
                (good, ['linear'], []), (good, ['linear'], [{'passed': False}])):
            self.assertEqual(arithmetic_status(records, names, kernels)['status'], 'failed')
        bad = copy.deepcopy(good)
        bad['linear'][1]['weight_reconstruction']['passed'] = False
        self.assertEqual(arithmetic_status(bad, ['linear'], [{'passed': True, 'dtype': 'torch.bfloat16'}])['status'], 'failed')

    def test_finalization_separates_cross_backend_drift_and_quality(self):
        report = dict(contract=W8_GATE_CONTRACT, precision_policy=precision_policy(), packed_vs_reference_logits={'passed': False},
            checks={name: dict(status='passed') for name in ('arithmetic', 'adapter')})
        self.assertTrue(finalize_gate(report))
        self.assertEqual(report['status'], 'passed')
        self.assertEqual(report['quality_status'], 'not_evaluated')
        self.assertFalse(report['deployment_validated'])
        self.assertFalse(report['packed_vs_reference_logits']['passed'])
        for changed in ({'contract': 'legacy'}, {'precision_policy': None}, {'precision_policy': {}},
                {'checks': {'arithmetic': {'status': 'passed'}}},
                {'checks': {'arithmetic': {'status': 'passed'}, 'adapter': {'status': 'passed'},
                            'dynamic_fastv': {'status': 'failed'}}},
                {'checks': {'arithmetic': {'status': 'passed'}, 'adapter': {'status': 'passed'},
                            'dynamic_fastv': {'status': 'not_run'}}},
                {'checks': {'arithmetic': {'status': 'failed'}, 'adapter': {'status': 'passed'}}}):
            candidate = dict(report, **changed)
            self.assertFalse(finalize_gate(candidate))
            self.assertEqual(candidate['accepted_for'], 'none; correctness gate failed')
        summary = gate_summary(report)
        self.assertEqual(summary['contract'], W8_GATE_CONTRACT)
        self.assertFalse(summary['packed_vs_reference_logits']['passed'])
        json.dumps(summary, allow_nan=False)

    def test_dtype_scope_cannot_waive_fp16_failures_or_omit_opt_in_coverage(self):
        calls = [{'phase': phase, 'weight_reconstruction': {'passed': True},
            'packed_vs_fp32': {'passed': True, 'actual_dtype': 'torch.bfloat16'}}
            for phase in ('prefill', 'decode')]
        bf16 = dict(dtype='torch.bfloat16', passed=True)
        fp16 = dict(dtype='torch.float16', passed=False)
        self.assertEqual(arithmetic_status({'linear': calls}, ['linear'], [bf16])['status'], 'passed')
        for kernels, allow in (([bf16, fp16], False), ([bf16, fp16], True), ([bf16], True)):
            self.assertEqual(arithmetic_status({'linear': calls}, ['linear'], kernels,
                allow_fp16=allow)['status'], 'failed')
        fp16['passed'] = True
        self.assertEqual(arithmetic_status({'linear': calls}, ['linear'], [bf16, fp16],
            allow_fp16=True)['status'], 'passed')
        for invalid in (None, 1, 'false'):
            with self.assertRaises(ValueError):
                precision_policy(invalid)

    def test_summary_keeps_all_failed_synthetic_cases_and_distinguishes_absence(self):
        cases = [dict(passed=False, dtype='torch.float16', m=33, k=2048, n=1024,
                      pattern='cancellation', max_abs=.01 + index, rms=.001)
                 for index in range(7)]
        report = dict(status='failed', kernel_checks=[{'passed': True}, *cases])
        summary = gate_summary(report)['synthetic_kernel_checks']
        self.assertTrue(summary['available'])
        self.assertEqual(summary['total'], 8)
        self.assertEqual(summary['passed'], 1)
        self.assertEqual(len(summary['failed_cases']), 7)  # No worst-five truncation.
        self.assertEqual(summary['failed_cases'][0]['case_index'], 1)
        self.assertEqual(summary['failed_cases'][-1]['max_abs'], 6.01)
        missing = gate_summary({})['synthetic_kernel_checks']
        self.assertFalse(missing['available'])
        self.assertIsNone(missing['total'])
        empty = gate_summary({'kernel_checks': []})['synthetic_kernel_checks']
        self.assertTrue(empty['available'])
        self.assertEqual(empty['total'], 0)
        json.dumps(summary, allow_nan=False)

    def test_runtime_rejects_partial_or_overclaimed_reports_and_accepts_both_measurement_backends(self):
        import importlib.metadata
        import transformers
        report = dict(status='passed', kind='bounded_w8_fastv_correctness_gate',
            contract=W8_GATE_CONTRACT, precision_policy=precision_policy(), runtime='packed', attention='sdpa', score_layer=1,
            checks={name: dict(status='passed') for name in ('arithmetic', 'adapter')},
            quality_status='not_evaluated', deployment_validated=False,
            precision_settings=precision_settings(),
            source_identity={'source': 'hash'}, model_identity={'model': 'hash'},
            environment=dict(torch=torch.__version__, transformers=transformers.__version__,
                triton=importlib.metadata.version('triton'), cuda=torch.version.cuda))
        with patch('evaluation.protocols.qat_w8_runtime.w8_source_identity', return_value={'source': 'hash'}), \
                patch('evaluation.protocols.qat_w8_runtime.w8_model_identity', return_value={'model': 'hash'}):
            for runtime in ('reference', 'packed'):
                self.assertIs(validate_w8_gate(report, '/unused', 'sdpa', runtime, 1), report)
                with self.assertRaisesRegex(ValueError, 'check-dynamic-fastv'):
                    validate_w8_gate(report, '/unused', 'sdpa', runtime, 1, dynamic_fastv=True)
                dynamic = copy.deepcopy(report)
                dynamic['checks']['dynamic_fastv'] = dict(status='passed',
                    generation_mode='uncached_full_prefix', score_layer=1)
                self.assertIs(validate_w8_gate(dynamic, '/unused', 'sdpa', runtime, 1, dynamic_fastv=True), dynamic)
                for change in ({'status': 'failed'}, {'generation_mode': 'cached'}, {'score_layer': 2}):
                    bad = copy.deepcopy(dynamic)
                    bad['checks']['dynamic_fastv'].update(change)
                    with self.assertRaisesRegex(ValueError, 'check-dynamic-fastv'):
                        validate_w8_gate(bad, '/unused', 'sdpa', runtime, 1, dynamic_fastv=True)
                with self.assertRaisesRegex(ValueError, 'precision scope differs'):
                    validate_w8_gate(report, '/unused', 'sdpa', runtime, 1, allow_fp16=True)
                opted = dict(report, precision_policy=precision_policy(True))
                self.assertIs(validate_w8_gate(opted, '/unused', 'sdpa', runtime, 1,
                    allow_fp16=True), opted)
                with self.assertRaisesRegex(ValueError, 'precision scope differs'):
                    validate_w8_gate(opted, '/unused', 'sdpa', runtime, 1)
            for change in ({'status': 'failed'}, {'contract': 'legacy'}, {'checks': {}},
                    {'precision_policy': {}},
                    {'quality_status': 'passed'}, {'deployment_validated': True},
                    {'source_identity': {}}, {'model_identity': {}}, {'environment': {}},
                    {'precision_settings': {}}):
                with self.assertRaises(ValueError):
                    validate_w8_gate(dict(report, **change), '/unused', 'sdpa', 'packed', 1)


class GateIntegrationTests(unittest.TestCase):
    def test_synthetic_execution_defaults_bf16_and_opt_in_runs_both(self):
        gate = gate_module()
        native_randn = torch.randn
        def cpu_randn(*args, **kw):
            kw.pop('device', None)
            return native_randn(*args, **kw)
        def cpu_linear(module, x):
            weight = (module.qweight.T.float().reshape(module.out_features, -1, 128)
                * module.scales.T[..., None]).reshape(module.out_features, module.in_features).to(x.dtype)
            module.audit['fused_calls'] += 1
            return fp32_linear_reference(x, weight)
        with patch.object(QATW8Linear, 'cuda', lambda module: module), \
                patch.object(QATW8Linear, 'forward', cpu_linear), \
                patch('torch.randn', side_effect=cpu_randn):
            for allow, count in ((False, 5), (True, 10)):
                cases = gate.kernel_check([(128, 2)], stress=True, allow_fp16=allow)
                self.assertEqual(len(cases), count)
                self.assertEqual({c['dtype'] for c in cases}, set(precision_policy(allow)['synthetic_dtypes']))
                self.assertTrue(all(c['passed'] for c in cases))

    def fixture(self):
        from evaluation.tests.test_fastv import tiny_model, image_inputs
        from transformers import Qwen3VLForConditionalGeneration
        config = tiny_model().config
        config.text_config.hidden_size = 128
        config.text_config.intermediate_size = 256
        config.text_config.head_dim = 32
        config.text_config.rope_parameters['mrope_section'] = [4, 4, 8]
        config.vision_config.out_hidden_size = 128
        model = Qwen3VLForConditionalGeneration(config).eval().bfloat16()
        sidecar = {}
        with torch.no_grad():
            for name, layer in model.named_modules():
                if isinstance(layer, torch.nn.Linear) and name.startswith('model.language_model.layers.'):
                    logs = torch.full((layer.out_features, layer.in_features // 128), -8.)
                    codes = torch.randint(-8, 8, layer.weight.shape)
                    weight = (codes * logs.exp().repeat_interleave(128, dim=1)).bfloat16()
                    layer.weight.copy_(weight)
                    sidecar[name + '.weight'] = weight
                    sidecar[name + '.log_scale'] = logs
                    if layer.bias is not None:
                        sidecar[name + '.bias'] = layer.bias.detach().clone()
        model.config.qat = dict(bits=8, group_size=128, num_replaced=28)
        model.config.qat_lora = dict(enabled=True, merged=True)
        class Inputs(dict):
            def to(self, device):
                return self  # Deliberate CPU-only fixture, never a deployed fallback.
        inputs = Inputs(image_inputs())
        processor = SimpleNamespace(image_processor=SimpleNamespace(),
            apply_chat_template=lambda *a, **kw: 'fixture')
        class Processor:
            image_processor = processor.image_processor
            apply_chat_template = processor.apply_chat_template
            def __call__(self, **kwargs):
                return inputs
        return model, sidecar, Processor()

    @torch.inference_mode()
    def exercise_gate(self, kernel_passed, dynamic=False):
        from PIL import Image
        gate = gate_module()
        model, sidecar, processor = self.fixture()
        stages = []
        progress = SimpleNamespace(event=lambda stage, **kw: stages.append(stage))
        def kernel_fixture(*args, records, **kwargs):
            records.append(dict(passed=kernel_passed, dtype='torch.bfloat16'))
        def cpu_packed(module, x):
            weight = (module.qweight.T.float().reshape(module.out_features, -1, module.group_size)
                      * module.scales.T[..., None]).reshape(module.out_features, module.in_features).to(x.dtype)
            module.audit['fused_calls'] += 1
            return F.linear(x, weight, module.bias)
        from evaluation.protocols.w8_parity_diagnostics import logits_stats
        def simulated_cross_backend_drift(*args, **kwargs):
            result = logits_stats(*args, **kwargs)
            if 'rtol' not in kwargs:
                result['passed'] = False
            return result
        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp)
            image = output / 'image.png'
            Image.new('RGB', (4, 4)).save(image)
            torch.save(sidecar, output / 'qat_quantized_weights.bin')
            args = SimpleNamespace(model=output, image=image, attn='sdpa', score_layer=1, prompt='fixture', allow_fp16=False,
                check_dynamic_fastv=dynamic)
            report = dict(contract=W8_GATE_CONTRACT, checks={})
            with patch.object(gate, 'kernel_check', side_effect=kernel_fixture), \
                    patch.object(gate, 'environment', return_value={'kind': 'CPU fixture'}), \
                    patch('evaluation.protocols.qat_w8_runtime.load_w8', return_value=(model, {})), \
                    patch('transformers.AutoProcessor.from_pretrained', return_value=processor), \
                    patch.object(model, 'cuda', return_value=model), \
                    patch('torch.cuda.max_memory_allocated', return_value=0), \
                    patch.object(QATW8Linear, 'forward', cpu_packed), \
                    patch('evaluation.protocols.w8_parity_diagnostics.logits_stats', side_effect=simulated_cross_backend_drift):
                if kernel_passed:
                    gate.run(args, report, output, progress)
                else:
                    with self.assertRaisesRegex(AssertionError, 'FP32-oracle v3 failed'):
                        gate.run(args, report, output, progress)
            self.assertFalse(report['packed_vs_reference_logits']['passed'])
            self.assertEqual(report['checks']['adapter']['status'], 'passed')
            self.assertEqual(len(report['checks']['adapter']['cached_replay_checks']), 3)
            self.assertIn('repeat_request_checks', stages)
            self.assertFalse(report['deployment_validated'])
            self.assertEqual(report['quality_status'], 'not_evaluated')
            self.assertEqual(report['checks']['arithmetic']['checked_modules'], 28)
            json.dumps(gate_summary(report), allow_nan=False)
            return report

    def test_legacy_logit_drift_does_not_prevent_adapter_checks_or_claim_quality(self):
        report = self.exercise_gate(True)
        self.assertEqual(report['status'], 'passed')

    def test_arithmetic_failure_still_runs_structural_checks_and_stays_failed(self):
        report = self.exercise_gate(False)
        self.assertEqual(report['status'], 'failed')

    def test_dynamic_supplement_is_exercised_in_full_gate_orchestration(self):
        report = self.exercise_gate(True, dynamic=True)
        self.assertEqual(report['status'], 'passed')
        self.assertEqual(report['checks']['dynamic_fastv']['status'], 'passed')


if __name__ == '__main__':
    torch.set_num_threads(1)
    unittest.main()
