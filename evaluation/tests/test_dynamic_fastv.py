"""CPU correctness fixtures, including forced recovery of discarded candidates."""
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from evaluation.protocols.dynamic_fastv_runtime import DynamicFastV, dynamic_fastv_greedy
from evaluation.protocols.fastv_runtime import FastVConfig, StaticFastV, gather_sequence
from evaluation.protocols.token_reduction_runtime import MeasuredGenerator, decoder_greedy, prepare_features
from evaluation.tests.dynamic_fastv_checks import append_token, dynamic_adapter_checks, native_uncached_logits
from evaluation.tests.test_fastv import tiny_model, image_inputs


class DynamicFastVTests(unittest.TestCase):
    @torch.inference_mode()
    def test_full_retention_native_logits_every_prefix_and_cached_greedy(self):
        for backend in ('eager', 'sdpa'):
            model = tiny_model(backend)
            features = prepare_features(model, image_inputs())
            state = DynamicFastV(model, features, FastVConfig(1., 1))
            prefix, embedding = features, None
            for step in range(5):
                actual = state.forward(embedding)
                expected = native_uncached_logits(model, prefix)
                torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-6)
                token = torch.tensor([[10 + step]])
                prefix = append_token(model, prefix, token, int(features[1].max()) + 1 + step)
                embedding = model.model.get_input_embeddings()(token)
            generated, stats = dynamic_fastv_greedy(model, features, 5, set(), FastVConfig(1., 1), fixed=True)
            cached, _ = decoder_greedy(model, features, 5, set(), fixed=True)
            self.assertTrue(torch.equal(generated, cached))
            self.assertEqual(stats['prefix_tokens_by_step'], [9, 10, 11, 12, 13])
            self.assertEqual(stats['decoder_token_layer_workload'], 4 * sum(range(9, 14)))
            self.assertEqual(stats['selection_calls'], 0)
            self.assertEqual(stats['final_kv_tokens_by_layer'], [0] * 4)

    @torch.inference_mode()
    def test_forced_reentry_original_positions_pending_deepstack_and_no_cache(self):
        for layer in (0, 1, 2):
            model = tiny_model()
            features = prepare_features(model, image_inputs())
            snapshots = [t.clone() for t in features[:3]] + [t.clone() for t in features[3]]
            state = DynamicFastV(model, features, FastVConfig(.5, layer))
            expected_prefix, embedding = features, None
            calls, gathered = [], []
            handles = [block.register_forward_pre_hook(
                lambda module, args, kw: calls.append((kw['use_cache'], kw['past_key_values'])),
                with_kwargs=True) for block in model.model.language_model.layers]
            def inspect_gather(hidden, positions, mask, deep, indices):
                result = gather_sequence(hidden, positions, mask, deep, indices)
                ranks = [i for i, p in enumerate(mask[0].nonzero().flatten().tolist()) if p in indices.tolist()]
                torch.testing.assert_close(result[1], positions[..., indices], rtol=0, atol=0)
                for actual, original in zip(result[3], deep):
                    torch.testing.assert_close(actual, original[ranks], rtol=0, atol=0)
                gathered.append(indices.tolist())
                return result
            try:
                with patch('transformers.cache_utils.DynamicCache.update', side_effect=AssertionError('KV write')):
                    for step, visual_positions in enumerate(([2, 3], [4, 5], [2, 3])):
                        scores = torch.zeros(9 + step)
                        scores[list(visual_positions)] = 1.
                        with patch('evaluation.protocols.fastv_runtime.final_query_scores', return_value=scores), \
                                patch('evaluation.protocols.fastv_runtime.gather_sequence', side_effect=inspect_gather):
                            actual = state.forward(embedding)
                        selected = sorted([0, 1, 6, 7, 8, *visual_positions, *range(9, 9 + step)])
                        reference = StaticFastV(model, expected_prefix, FastVConfig(.5, layer))
                        expected = reference.forward(use_cache=False, fixed_indices=torch.tensor(selected))
                        torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-6)
                        for a, b in zip(state.prefix[:3], expected_prefix[:3]):
                            torch.testing.assert_close(a, b, rtol=0, atol=0)
                        # Every replay begins with all four original candidates.
                        self.assertEqual(int(state.prefix[2].sum()), 4)
                        token = torch.tensor([[20 + step]])
                        expected_prefix = append_token(model, expected_prefix, token, int(features[1].max()) + 1 + step)
                        embedding = model.model.get_input_embeddings()(token)
            finally:
                for handle in handles:
                    handle.remove()
            self.assertTrue(all(use_cache is False and cache is None for use_cache, cache in calls))
            self.assertEqual(len(gathered), 3)
            stats = state.telemetry()
            self.assertEqual(stats['retained_original_visual_ids_by_step'], [[0, 1], [2, 3], [0, 1]])
            self.assertEqual(stats['reentered_visual_tokens_by_step'], [0, 2, 2])
            self.assertEqual(stats['selection_calls'], 3)
            self.assertEqual(stats['recomputed_prefix_tokens'], 21)
            self.assertEqual(stats['final_kv_bytes'], 0)
            self.assertEqual(stats['decoder_layer_tokens_by_step'],
                [[9 + s] * (layer + 1) + [7 + s] * (3 - layer) for s in range(3)])
            for actual, original in zip([*features[:3], *features[3]], snapshots):
                torch.testing.assert_close(actual, original, rtol=0, atol=0)

    @torch.inference_mode()
    def test_eos_fixed_cap_no_visual_and_repeated_requests(self):
        model = tiny_model()
        features = prepare_features(model, image_inputs())
        config = FastVConfig(.5, 1)
        first = int(DynamicFastV(model, features, config).forward().argmax(-1))
        stopped, stats = dynamic_fastv_greedy(model, features, 5, {first}, config)
        self.assertEqual(stopped.numel(), 1)
        self.assertEqual(stats['prefix_evaluations'], 1)
        a, sa = dynamic_fastv_greedy(model, features, 5, {first}, config, fixed=True)
        b, sb = dynamic_fastv_greedy(model, features, 5, {first}, config, fixed=True)
        self.assertEqual(a.numel(), 5)
        self.assertTrue(torch.equal(a, b))
        self.assertEqual(sa['retained_original_visual_ids_by_step'], sb['retained_original_visual_ids_by_step'])
        text = prepare_features(model, dict(input_ids=torch.tensor([[1, 2, 3]])))
        generated, stats = dynamic_fastv_greedy(model, text, 3, set(), config)
        native, _ = decoder_greedy(model, text, 3, set())
        self.assertTrue(torch.equal(generated, native))
        self.assertEqual(stats['selection_calls'], 0)
        self.assertEqual(stats['retained_original_visual_ids_by_step'], [[], [], []])
        json.dumps(stats, allow_nan=False)

    @torch.inference_mode()
    def test_invalid_steps_context_training_and_nonfinite_fail_closed(self):
        model = tiny_model()
        features = prepare_features(model, image_inputs())
        config = FastVConfig(.5, 1)
        for cap in (0, -1, True):
            with self.assertRaises(ValueError):
                dynamic_fastv_greedy(model, features, cap, set(), config)
        with self.assertRaises(ValueError):
            dynamic_fastv_greedy(model, features, 1024, set(), config)
        state = DynamicFastV(model, features, config)
        with self.assertRaises(ValueError):
            state.forward(features[0][:, :1])
        state.forward()
        for bad in (None, features[0][:, :2]):
            with self.assertRaises(ValueError):
                state.forward(bad)
        with patch.object(StaticFastV, 'forward', return_value=torch.full((1, 1, 128), float('nan'))):
            with self.assertRaisesRegex(RuntimeError, 'Nonfinite'):
                # Supplying logits without state is intentional fault injection.
                dynamic_fastv_greedy(model, features, 1, set(), config)
        with self.assertRaises(ValueError):
            DynamicFastV(model.train(), features, config)

    @torch.inference_mode()
    def test_measured_generator_dispatch_and_recomputation_accounting(self):
        model = tiny_model()
        job = dict(model='qat_w8', method='dynamic_fastv', retention=.5, w8_runtime='reference',
            policy=dict(max_new_tokens=3, profile_samples=0, profile_tokens=3, fastv_score_layer=1))
        with tempfile.TemporaryDirectory() as tmp, patch('torch.cuda.synchronize'), \
                patch('torch.cuda.reset_peak_memory_stats'), patch('torch.cuda.max_memory_allocated', return_value=0):
            generator = MeasuredGenerator(model, job, tmp, {'fused_calls': 0})
            inputs = image_inputs()
            output = generator(**inputs)
            record = json.loads((Path(tmp) / 'telemetry.jsonl').read_text())
            self.assertEqual(output.shape[1], 9 + record['prefix_evaluations'])
            self.assertEqual(record['input_visual_tokens'], 2)
            self.assertEqual(record['prefill_token_layer_workload'], 32)
            self.assertEqual(record['decoder_token_layer_workload'],
                sum(32 + 4 * s for s in range(record['prefix_evaluations'])))
            self.assertEqual(record['selection_calls'], record['output_text_tokens'])
            self.assertEqual(record['generation_mode'], 'uncached_full_prefix')
            from evaluation.runners.run_token_reduction_matrix import aggregate_telemetry
            aggregate = aggregate_telemetry([record])
            self.assertEqual(aggregate['decoder_token_layer_workload']['total'], record['decoder_token_layer_workload'])
            self.assertEqual(aggregate['selection_calls']['total'], record['output_text_tokens'])
            for bad in (dict(inputs, image_grid_thw=torch.tensor([[1, 4, 4], [1, 4, 4]])),
                        dict(inputs, pixel_values_videos=torch.zeros(1)),
                        dict(inputs, attention_mask=inputs['attention_mask'] * 0)):
                with self.assertRaises(ValueError):
                    generator(**bad)

    @torch.inference_mode()
    def test_supplemental_gate_runs_and_detects_native_mismatch(self):
        model = tiny_model()
        features = prepare_features(model, image_inputs())
        progress = SimpleNamespace(event=lambda *args, **kw: None)
        result = dynamic_adapter_checks(model, features, 1, progress)
        self.assertEqual(result['status'], 'passed', result['failures'])
        with patch('evaluation.tests.dynamic_fastv_checks.native_uncached_logits',
                   return_value=torch.zeros((1, 1, 128))):
            bad = dynamic_adapter_checks(model, features, 1, progress)
        self.assertEqual(bad['status'], 'failed')
        self.assertTrue(bad['failures'])


if __name__ == '__main__':
    torch.set_num_threads(1)
    unittest.main()
