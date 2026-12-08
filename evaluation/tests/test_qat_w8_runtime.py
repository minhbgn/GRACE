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
from evaluation.protocols.qat_w8_runtime import recover_codes, QATW8Linear, convert_w8, validate_w8_gate, load_w8


class W8Tests(unittest.TestCase):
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
            with self.assertRaisesRegex(RuntimeError, 'no fallback'):
                packed(torch.ones(1, 256, dtype=dtype))

    def test_off_grid_nonfinite_out_of_range_and_scale_contracts_rejected(self):
        scale = torch.full((64,), -3.)
        weight = (torch.randint(-128, 128, (64, 128)) * scale.exp()[:, None]).bfloat16()
        bad = weight.clone()
        bad[0, 0] = .013
        for candidate, scales in ((bad, scale), (weight * float('nan'), scale),
                (weight, scale * float('inf')), (weight, scale[:1]), (weight, scale.half()),
                (torch.ones_like(weight) * 100, scale)):
            with self.assertRaises(ValueError):
                recover_codes(candidate, scales)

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

    def test_gate_rejects_changed_or_missing_evidence(self):
        for report in ({}, {'status': 'failed'}, {'status': 'passed', 'kind': 'wrong'}):
            with self.assertRaisesRegex(ValueError, 'passed W8'):
                validate_w8_gate(report, '/unused', 'sdpa', 'packed')
        report = dict(status='passed', kind='bounded_w8_fastv_correctness_gate', runtime='packed',
            attention='sdpa', score_layer=1, source_identity={'old': 'hash'})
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
