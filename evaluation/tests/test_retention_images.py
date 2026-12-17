"""Synthetic CPU parity, fast path coverage and gate failures for the retention follow-up."""
import unittest
from unittest.mock import patch

import torch
from transformers import Qwen3VLForConditionalGeneration

from evaluation.protocols import postquant_images as p
from evaluation.protocols import retention_images as runtime
from evaluation.protocols.feature_selectors import ReductionConfig
from evaluation.protocols.video_reducers import sparse_selection
from evaluation.tests.check_video_reducers import compare_image_prefill
from evaluation.tests.test_fastv import tiny_model


class RetentionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cfg = tiny_model().config
        cfg.text_config.num_hidden_layers = 28
        cls.model = Qwen3VLForConditionalGeneration(cfg).eval().bfloat16()
        cls.policy = dict(fastv_score_layer=1, feature_reduction=p.read(p.EXP/'feature_reduction.json'))

    @staticmethod
    def features(n):
        torch.manual_seed(42)
        h = torch.randn(1, n+40, 32).bfloat16()
        mask = torch.zeros(1, n+40, dtype=torch.bool)
        mask[:, 10:10+n] = True
        positions = torch.arange(n+40).expand(3, 1, -1).clone()
        positions[1, 0, mask[0]] //= 2
        positions[2, 0, mask[0]] //= 3
        return h, positions, mask, [torch.randn(n,32).bfloat16() for _ in range(3)]

    @torch.inference_mode()
    def test_full_size_parity_at_both_budgets(self):
        features = self.features(576)
        copies = [x.clone() for x in (*features[:3], *features[3])]
        for r in (.1, .5):
            for m in p.FOLLOWUP[1:]:
                with self.subTest(method=m, retention=r):
                    result = compare_image_prefill(self.model, features, self.policy, m, r)
                    if m != 'sparsevlm':
                        expected = 4 + 8*int(576*r/8) if m == 'dart' else round(576*r)
                        self.assertEqual(result['retained_visual_tokens'], expected)
        for x, y in zip(copies, (*features[:3], *features[3]), strict=True):
            self.assertTrue(torch.equal(x, y))

    @torch.inference_mode()
    def test_eos_and_trace_contract_on_small_spans(self):
        for n in (1, 17):
            features = self.features(n)
            for method in p.FOLLOWUP[1:]:
                with self.subTest(method=method, n=n):
                    tokens, t = runtime.generate(self.model, features, method, 4, set(range(128)),
                                                 self.policy, .1)
                    self.assertEqual(tokens.numel(), 1)
                    t.update(index=3, original_input_visual_tokens=n, input_text_tokens=40, output_text_tokens=1,
                             fixed_output_profile_seconds=[], fixed_output_profile_tokens=32, model_seconds=1.,
                             fused_w8_calls=1, fused_int4_calls=0, peak_gpu_allocated_bytes=1, max_new_tokens=256)
                    t.setdefault('decoder_token_layer_workload', sum(t['decoder_layer_visual_tokens'])+28*40)
                    t.setdefault('decode_recompute_token_layer_workload', 0)
                    p.validate_trace(method, t, 3, .1)

    @torch.inference_mode()
    def test_cached_keys_reused_and_fixed_rank_skipped(self):
        features = self.features(128)
        projection = self.model.model.language_model.layers[1].self_attn.k_proj
        for method in ('fastv', 'dart', 'sparsevlm_fixed', 'sparsevlm'):
            with patch.object(projection, 'forward', wraps=projection.forward) as key, \
                    patch.object(torch.linalg, 'matrix_rank', wraps=torch.linalg.matrix_rank) as rank:
                runtime.generate(self.model, features, method, 1, set(), self.policy, .1)
                self.assertEqual(key.call_count, 1)
                self.assertEqual(rank.call_count, 3 if method == 'sparsevlm' else 0)
        with patch.object(torch.linalg, 'matrix_rank', side_effect=AssertionError):
            _, _, receipt = sparse_selection(torch.rand(10, 128), None,
                ReductionConfig('sparsevlm_fixed', .1), measure_fixed_rank=False)
            self.assertIsNone(p.sparse_rank(receipt, 'sparsevlm_fixed', 128))
            for invalid in ({}, dict(receipt, priority_rank=0), dict(priority_rank=129)):
                with self.assertRaises(ValueError):
                    p.sparse_rank(invalid, 'sparsevlm_fixed', 128)
            with self.assertRaises(ValueError):
                p.sparse_rank(receipt, 'sparsevlm', 128)

    @torch.inference_mode()
    def test_bad_memberships_and_context_fail_closed(self):
        h, pos, mask, deep = f = self.features(8)
        for groups in ([(0, [0,1])], [(2, [3,4])], [(9, [9])]):
            with self.assertRaises(ValueError):
                runtime.compact(h, mask, deep, (), 1, 10, 8, [0,1], groups)
        with self.assertRaises(ValueError):
            runtime.generate(self.model, f, 'fastv', 1024, set(), self.policy, .1)
        with self.assertRaisesRegex(ValueError, 'contiguous'):
            mask[0, 13] = False
            runtime.generate(self.model, f, 'fastv', 1, set(), self.policy, .1)
