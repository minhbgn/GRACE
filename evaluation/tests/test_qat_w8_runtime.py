"""CPU conversion evidence: saved learned scales, export consistency, no fallback."""
from pathlib import Path
import sys
import json
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'qwen-vl-finetune'))
from evaluation.protocols.qat_w8_runtime import (recover_codes, QATW8Linear, convert_w8,
    validate_w8_gate, load_w8, check_activation_precision)


class W8Tests(unittest.TestCase):
    def test_fp16_dispatch_and_autocast_require_explicit_opt_in(self):
        codes = torch.zeros((2, 128), dtype=torch.int8)
        scales = torch.ones((2, 1))
        x = torch.ones((1, 128), dtype=torch.float16)
        denied = QATW8Linear(codes, scales, None, {'fused_calls': 0})
        with self.assertRaisesRegex(RuntimeError, '--allow-fp16'):
            denied(x)  # Must reject before kernel import or dispatch.
        self.assertEqual(denied.audit['fused_calls'], 0)
        check_activation_precision(x, True)
        permitted = QATW8Linear(codes, scales, None, {'fused_calls': 0}, allow_fp16=True)
        with self.assertRaisesRegex(RuntimeError, 'no fallback'):
            permitted(x)  # Opt-in permits dtype, not CPU execution.
        with torch.autocast('cpu', dtype=torch.float16):
            with self.assertRaisesRegex(RuntimeError, '--allow-fp16'):
                denied(x.bfloat16())
            check_activation_precision(x.bfloat16(), True)

    def test_fp16_export_is_rejected_atomically_by_default(self):
        model, sidecar = self.fake_export()
        model.half()
        sidecar = {name: tensor.half() for name, tensor in sidecar.items()}
        # Use exact scales after the dtype change so opt-in has a valid grid.
        for name in [key[:-7] for key in sidecar if key.endswith('.weight')]:
            weight = (torch.ones_like(sidecar[name + '.weight']) *
                      sidecar[name + '.log_scale'].float().exp()[:, None]).half()
            sidecar[name + '.weight'] = weight
            model.get_submodule(name).weight.data.copy_(weight)
        original = model.get_submodule('model.language_model.layers.0.self_attn.q_proj')
        with self.assertRaisesRegex(ValueError, 'FP16 export disabled'):
            convert_w8(model, sidecar, sidecar_sha256='fixture')
        self.assertIs(model.get_submodule('model.language_model.layers.0.self_attn.q_proj'), original)
        audit = convert_w8(model, sidecar, sidecar_sha256='fixture', allow_fp16=True)
        self.assertTrue(audit['precision_policy']['allow_fp16'])
        self.assertTrue(model.get_submodule('model.language_model.layers.0.self_attn.q_proj').allow_fp16)

    def test_direct_kernel_entry_cannot_bypass_precision_guard(self):
        from evaluation.protocols.int8_gemm import int8_matmul
        # Host fixture only: the fake kernel never runs any CUDA operations.
        x = SimpleNamespace(dtype=torch.float16, device=torch.device('cpu'),
            is_cuda=True, is_contiguous=lambda: True, shape=(1, 128))
        module = SimpleNamespace(allow_fp16=False, in_features=128, out_features=2,
            group_size=128, qweight=torch.zeros((128, 2), dtype=torch.int8),
            scales=torch.ones((1, 2)))
        with patch('evaluation.protocols.int8_gemm._w8_gemm') as kernel:
            with self.assertRaisesRegex(RuntimeError, '--allow-fp16'):
                int8_matmul(x, module)
            kernel.__getitem__.assert_not_called()
            module.allow_fp16 = True
            output = int8_matmul(x, module)
            self.assertEqual(output.dtype, torch.float16)
            kernel.__getitem__.return_value.assert_called_once()

    def test_all_signed_codes_and_learned_scales_reconstruct_bitwise(self):
        for dtype in (torch.float16, torch.bfloat16, torch.float32):
            codes = torch.arange(-128, 128).repeat(64, 1)
            log_scale = torch.linspace(-9., -1., 128)
            weight = (codes * log_scale.exp().reshape(64, 2).repeat_interleave(128, 1)).to(dtype)
            recovered, scale = recover_codes(weight, log_scale)
            self.assertTrue(torch.equal(recovered, codes.to(torch.int8)))
            self.assertTrue(torch.equal(scale.flatten(), log_scale.exp()))
            packed = QATW8Linear(recovered, scale, None, {'fused_calls': 0})
            restored = (packed.qweight.T.float().reshape(64, 2, 128) * scale[..., None]).reshape_as(weight).to(dtype)
            self.assertTrue(torch.equal(restored, weight))
            self.assertEqual(packed.qweight.element_size(), 1)
            self.assertEqual(packed.scales.dtype, torch.float32)
            self.assertFalse(any(p.is_floating_point() and p.shape == weight.shape for p in packed.buffers()))
            with self.assertRaisesRegex(RuntimeError, 'disabled' if dtype == torch.float16 else 'no fallback'):
                packed(torch.ones(1, 256, dtype=dtype))

    def test_off_grid_nonfinite_out_of_range_and_scale_contracts_rejected(self):
        scale = torch.full((64,), -3.)
        weight = (torch.randint(-128, 128, (64, 128)) * scale.exp()[:, None]).bfloat16()
        bad = weight.clone()
        bad[0, 0] = .013
        for candidate, scales in ((bad, scale), (weight * float('nan'), scale),
                (weight, scale * float('inf')), (weight, scale[:1]), (weight, scale.long()),
                (weight, scale.double()),
                (torch.ones_like(weight) * 100, scale)):
            with self.assertRaises(ValueError):
                recover_codes(candidate, scales)

    def test_saved_scale_dtype_matches_real_qat_exporter(self):
        from qwenvl.train.qat_modules import QuantizedLinear, materialize_quantized_state_dict
        for saved_dtype in (torch.float16, torch.bfloat16, torch.float32):
            with self.subTest(saved_dtype=saved_dtype):
                torch.manual_seed(42)
                layer = QuantizedLinear.from_linear(nn.Linear(256, 64, bias=False), bits=8,
                    group_size=128).to(dtype=saved_dtype)
                model = nn.Module()
                model.linear = layer
                sidecar = materialize_quantized_state_dict(model)
                weight, logs = sidecar['linear.weight'], sidecar['linear.log_scale']
                self.assertEqual(logs.dtype, saved_dtype)
                saved_logs = logs.clone()
                recovered, scale = recover_codes(weight, logs)
                expected_scale = logs.float().exp().reshape(64, 2)
                expected_codes = (layer.weight.detach().float().reshape(64, 2, 128) /
                                  expected_scale[..., None]).round().clamp(-128, 127).reshape_as(weight)
                torch.testing.assert_close(recovered, expected_codes.to(torch.int8), rtol=0, atol=0)
                torch.testing.assert_close(scale, expected_scale, rtol=0, atol=0)
                restored = (recovered.float().reshape(64, 2, 128) * scale[..., None]).reshape_as(weight).to(weight.dtype)
                self.assertTrue(torch.equal(restored, weight))
                self.assertTrue(torch.equal(logs, saved_logs))
                self.assertEqual(logs.dtype, saved_dtype)
                self.assertEqual(scale.dtype, torch.float32)
                if saved_dtype != torch.float32:
                    self.assertFalse(torch.equal(scale.flatten(), logs.exp().float()))

    def test_low_precision_scale_still_requires_exact_export_grid(self):
        logs = torch.tensor([-3.013], dtype=torch.bfloat16)
        # Weights from a different scale cannot be made valid merely by accepting
        # BF16 metadata. Reconstruction remains bitwise, with no recalibration.
        weight = torch.full((1, 128), .013, dtype=torch.bfloat16)
        with self.assertRaisesRegex(ValueError, 'reconstruction differs'):
            recover_codes(weight, logs)

    def fake_export(self):
        model = nn.Module()
        model.model = nn.Module()
        model.model.language_model = nn.Module()
        model.model.language_model.layers = nn.ModuleList([nn.Module()])
        layer = model.model.language_model.layers[0]
        layer.self_attn, layer.mlp = nn.Module(), nn.Module()
        for name in ('q_proj', 'k_proj', 'v_proj', 'o_proj'):
            setattr(layer.self_attn, name, nn.Linear(128, 128, bias=True).bfloat16())
        for name in ('gate_proj', 'up_proj', 'down_proj'):
            setattr(layer.mlp, name, nn.Linear(128, 128, bias=False).bfloat16())
        model.config = SimpleNamespace(qat={'bits': 8, 'group_size': 128, 'num_replaced': 7},
            qat_lora={'enabled': True, 'merged': True}, text_config=SimpleNamespace(num_hidden_layers=1))
        sidecar = {}
        with torch.no_grad():
            for name, module in model.named_modules():
                if isinstance(module, nn.Linear):
                    scale = torch.full((128,), -5.)
                    module.weight.copy_((torch.randint(-128, 128, (128, 128)) * scale.exp()[:, None]).bfloat16())
                    sidecar[name + '.weight'] = module.weight.detach().clone()
                    sidecar[name + '.log_scale'] = scale
                    if module.bias is not None:
                        sidecar[name + '.bias'] = module.bias.detach().clone()
        return model, sidecar

    def test_full_coverage_and_validation_before_replacement(self):
        model, sidecar = self.fake_export()
        original = model.get_submodule('model.language_model.layers.0.self_attn.q_proj')
        key = 'model.language_model.layers.0.self_attn.v_proj.weight'
        sidecar[key][0, 0] += 1
        with self.assertRaisesRegex(ValueError, 'Sidecar/export'):
            convert_w8(model, sidecar, sidecar_sha256='test')
        self.assertIs(model.get_submodule('model.language_model.layers.0.self_attn.q_proj'), original)
        model, sidecar = self.fake_export()
        audit = convert_w8(model, sidecar, sidecar_sha256='test')
        self.assertEqual(audit['converted_modules'], 7)
        self.assertEqual(audit['fused_calls'], 0)
        self.assertIsInstance(model.get_submodule('model.language_model.layers.0.self_attn.q_proj'), QATW8Linear)
        model, sidecar = self.fake_export()
        sidecar.pop(next(key for key in sidecar if key.endswith('.log_scale')))
        with self.assertRaisesRegex(ValueError, 'exactly the decoder'):
            convert_w8(model, sidecar, sidecar_sha256='test')

    def test_conversion_accepts_saved_bf16_scales_and_reports_bad_module(self):
        model, sidecar = self.fake_export()
        for key in sidecar:
            if key.endswith('.log_scale'):
                sidecar[key] = sidecar[key].bfloat16()  # -5 is represented exactly
        audit = convert_w8(model, sidecar, sidecar_sha256='bf16-scale-fixture')
        self.assertEqual(audit['converted_modules'], 7)
        self.assertTrue(all(item['source_log_scale_dtype'] == 'torch.bfloat16' for item in audit['modules']))
        self.assertTrue(all(item['source_log_scale_shape'] == [128] for item in audit['modules']))
        model, sidecar = self.fake_export()
        name = 'model.language_model.layers.0.mlp.down_proj'
        original = model.get_submodule(name)
        sidecar[name + '.log_scale'] = torch.zeros(1, dtype=torch.bfloat16)
        with self.assertRaisesRegex(ValueError, name + ': Expected one learned log_scale per group') as caught:
            convert_w8(model, sidecar, sidecar_sha256='bad-count-fixture')
        self.assertIn('log_scale_dtype=torch.bfloat16', str(caught.exception))
        self.assertIn('log_scale_shape=(1,)', str(caught.exception))
        self.assertIs(model.get_submodule(name), original)

    def test_gate_rejects_changed_or_missing_evidence(self):
        for report in ({}, {'status': 'failed'}, {'status': 'passed', 'kind': 'wrong'}):
            with self.assertRaisesRegex(ValueError, 'passed W8'):
                validate_w8_gate(report, '/unused', 'sdpa', 'packed')
        report = dict(status='passed', kind='bounded_w8_fastv_correctness_gate', runtime='packed',
            attention='sdpa', score_layer=1, source_identity={'old': 'hash'})
        with self.assertRaisesRegex(ValueError, 'contract missing/obsolete'):
            validate_w8_gate(report, '/unused', 'sdpa', 'packed', 1)
        from evaluation.protocols.w8_gate_contract import W8_GATE_CONTRACT, precision_policy
        report.update(contract=W8_GATE_CONTRACT, precision_policy=precision_policy(), quality_status='not_evaluated', deployment_validated=False,
            checks={name: {'status': 'passed'} for name in ('arithmetic', 'adapter')})
        with self.assertRaisesRegex(ValueError, 'source changed'):
            validate_w8_gate(report, '/unused', 'sdpa', 'packed', 1)
        with self.assertRaisesRegex(ValueError, 'attention/layer'):
            validate_w8_gate(report, '/unused', 'sdpa', 'packed', 0)

    def test_loader_requires_completed_merged_ce_only_control(self):
        model, _ = self.fake_export()
        summary = dict(method='qat', complete=True, profile=False, global_step=256)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)
            (path / 'EXPORT_COMPLETE').write_text('test fixture')
            (path / 'run_summary.json').write_text(json.dumps(summary))
            with patch('transformers.Qwen3VLForConditionalGeneration.from_pretrained', return_value=model), \
                    patch.object(model, 'to', return_value=model), patch.object(model, 'eval', return_value=model):
                loaded, audit = load_w8(path)
                self.assertIs(loaded, model)
                self.assertEqual(audit['converted_modules'], 0)
                self.assertIn('floating-point linears', audit['runtime'])
                reference_linear = model.get_submodule('model.language_model.layers.0.self_attn.q_proj')
                with self.assertRaisesRegex(RuntimeError, '--allow-fp16'):
                    reference_linear(torch.ones(1, 128, dtype=torch.float16))
                with self.assertRaisesRegex(RuntimeError, '--allow-fp16'):
                    reference_linear(input=torch.ones(1, 128, dtype=torch.float16))
                with torch.autocast('cpu', dtype=torch.float16):
                    with self.assertRaisesRegex(RuntimeError, '--allow-fp16'):
                        reference_linear(torch.ones(1, 128, dtype=torch.bfloat16))
                model.config.qat_lora['merged'] = False
                with self.assertRaisesRegex(ValueError, 'completed W8'):
                    load_w8(path)
            for changed in ({'method': 'grace'}, {'profile': True}, {'complete': False}, {'global_step': 10}):
                (path / 'run_summary.json').write_text(json.dumps(dict(summary, **changed)))
                with self.assertRaisesRegex(ValueError, 'CE-only'):
                    load_w8(path)


if __name__ == '__main__':
    torch.set_num_threads(1)
    unittest.main()
