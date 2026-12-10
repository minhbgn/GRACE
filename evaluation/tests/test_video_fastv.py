"""CPU Qwen3-VL graph/cache/position contracts; no checkpoints or datasets."""
import copy
from collections import Counter
import unittest
from unittest.mock import patch

import torch

from evaluation.tests.test_fastv import tiny_model
from evaluation.tests.video_fastv_checks import (
    full_prefix_reference, score_layer_inputs, reconstructed_prefix_reference, reference_selection,
)
from evaluation.protocols.fastv_runtime import FastVConfig, final_query_scores, retained_indices
from evaluation.protocols.video_fastv_runtime import (
    ChunkedStaticFastV, offset_causal_mask, pack_indices, unpack_indices,
    validate_features, validate_video_inputs, video_fastv_greedy,
)
from evaluation.protocols.video_memory_runtime import decoder_greedy_chunked


def features(count=19):
    torch.manual_seed(31)
    hidden = torch.randn(1, count, 32)
    mask = (torch.arange(count) % 5 < 3)[None]
    mask[:, 0] = mask[:, -1] = False
    positions = torch.arange(count).expand(3, 1, count).clone()
    positions[1, 0, mask[0]] //= 2
    positions[2, 0, mask[0]] //= 3
    return hidden, positions, mask, [torch.randn(int(mask.sum()), 32) for _ in range(3)]


class VideoFastVTests(unittest.TestCase):
    @torch.inference_mode()
    def test_actual_gate_independent_checks_with_video_encoder_and_ragged_prefill(self):
        from evaluation.tests.check_video_fastv_w8 import capture_logits, check_small_references
        from evaluation.protocols.postquant_video_worker import streamed_vision, measured_once
        model = tiny_model().bfloat16()
        model.config.text_config.max_position_embeddings = 2048
        model.generation_config.eos_token_id = 127
        native_video = model.model.get_video_features
        for count in (16, 513, 1025):
            with self.subTest(count=count):
                ids = torch.tensor([[1, 122, 121, 121, 121, 121, 123, 5,
                    122, 121, 121, 121, 121, 123, *([6] * (count - 15)), 4]])
                inputs = dict(input_ids=ids, attention_mask=torch.ones_like(ids),
                    mm_token_type_ids=(ids == 121).long() * 2, video_grid_thw=torch.tensor([[2, 4, 4]]),
                    pixel_values_videos=torch.randn(32, 3 * 2 * 16 * 16).bfloat16(),
                    _video_adaptation=dict(temporal_groups=2))
                outputs, captured = {}, []
                with streamed_vision(model):
                    for name, method, retention in [('baseline', 'baseline', 1.),
                            ('fastv_r100', 'fastv', 1.), ('fastv_r050', 'fastv', .5)]:
                        with capture_logits(model) as logits:
                            generated, stats = measured_once(model, inputs, method, 8, fixed=True,
                                retention=retention, capture_features=captured.append if name == 'baseline' else None)
                        outputs[name] = generated, logits, stats
                    result = check_small_references(model, inputs, captured[0], native_video, outputs)
                self.assertTrue(result['passed'], str(dict(features=[r['passed'] for r in result['features']],
                    selection=result['global_selected_ids_exact'],
                    baseline=[(r['passed'], r['max_abs']) for r in result['baseline_replay']],
                    pruned=[(r['passed'], r['max_abs']) for r in result['fastv_r050_replay']])))
                if count == 16:
                    # A passing zip of the surviving tensors cannot hide a
                    # missing DeepStack level, even if those tensors agree.
                    missing = (*captured[0][:3], captured[0][3][:-1])
                    incomplete = check_small_references(model, inputs, missing, native_video, outputs)
                    self.assertFalse(incomplete['passed'])
                    self.assertTrue(incomplete['failure_summary']['feature_coverage'])
                    # Report the failing path and one-based step, while still
                    # completing the other independent numeric comparisons.
                    def changed_reference(*args, **kwargs):
                        value = full_prefix_reference(*args, **kwargs)
                        return value + 1 if kwargs.get('indices') is not None and len(kwargs.get('tokens', ())) == 3 else value
                    with patch('evaluation.tests.video_fastv_checks.full_prefix_reference', side_effect=changed_reference):
                        changed = check_small_references(model, inputs, captured[0], native_video, outputs)
                    self.assertTrue(changed['passed'])
                    self.assertFalse(changed['cross_shape_diagnostics']['fastv_r050_replay'][3]['passed'])
                    def changed_matched(*args, **kwargs):
                        value = reconstructed_prefix_reference(*args, **kwargs)
                        if kwargs.get('indices') is not None:
                            value['logits'][3] = value['logits'][3] + 1
                        return value
                    with patch('evaluation.tests.video_fastv_checks.reconstructed_prefix_reference', side_effect=changed_matched):
                        changed = check_small_references(model, inputs, captured[0], native_video, outputs)
                    self.assertFalse(changed['passed'])
                    self.assertEqual(changed['failure_summary']['baseline_steps_1based'], [])
                    self.assertEqual(changed['failure_summary']['fastv_r050_steps_1based'], [4])

    @torch.inference_mode()
    def test_prefix_reconstruction_is_independent_and_matches_fp32_full_prefix(self):
        from transformers.cache_utils import DynamicCache
        for backend in ('eager', 'sdpa'):
            model, prepared = tiny_model(backend), features()
            for score_layer in (0, 1, 2):
                state = ChunkedStaticFastV(model, prepared, FastVConfig(.5, score_layer), cap=4,
                    chunk_size=3, require_bf16=False)
                actual = [state.prefill()]
                tokens = [10, 11, 12]
                for token in tokens:
                    actual.append(state.decode(model.model.get_input_embeddings()(torch.tensor([[token]]))))
                with patch.object(DynamicCache, 'update', side_effect=AssertionError('reference must not update a cache')), \
                        patch.object(type(model.model.language_model.layers[0]), 'forward',
                            side_effect=AssertionError('reference must not call the production layer forward')):
                    reference = reconstructed_prefix_reference(model, prepared, indices=state.indices,
                        score_layer=score_layer, tokens=tokens, chunk_size=3)
                self.assertEqual(reference_selection(reference['scores'], prepared[2][0], .5), state.indices.tolist())
                for step, value in enumerate(reference['logits']):
                    torch.testing.assert_close(value, actual[step], rtol=1e-5, atol=1e-6)
                    expected = full_prefix_reference(model, prepared, indices=state.indices,
                        score_layer=score_layer, tokens=tokens[:step])
                    torch.testing.assert_close(value, expected, rtol=1e-5, atol=1e-6)
                self.assertFalse(reference['dynamic_cache_used'])
        self.assertEqual(reference_selection(torch.ones(7), torch.tensor([False, True, True, True, True, True, False]), .5),
            [0, 1, 2, 6])

    @torch.inference_mode()
    def test_reconstructed_bf16_reference_matches_actual_sdpa_dispatch(self):
        from evaluation.tests.check_video_fastv_w8 import capture_logits
        sdpa = torch.nn.functional.scaled_dot_product_attention
        model = tiny_model().bfloat16()
        model.config.text_config.max_position_embeddings = 2048
        for count in (511, 512, 513, 1023, 1024, 1025, 1167):
            with self.subTest(count=count):
                h, p, m, d = features(count)
                if count == 1167:
                    # Match the returned fixture's 1,080 visual + 87 text
                    # budget with separated temporal spans: upper r50 chunks
                    # must be 512/115, rather than 512/512/143 below pruning.
                    m = torch.zeros((1, count), dtype=torch.bool)
                    for group in range(24):
                        m[:, 8 + 48 * group:8 + 48 * group + 45] = True
                    d = [torch.randn(int(m.sum()), 32) for _ in range(3)]
                prepared = h.bfloat16(), p, m, [level.bfloat16() for level in d]
                for retention in (1., .5):
                    calls = []
                    def record(*args, **kwargs):
                        mask = kwargs.get('attn_mask')
                        calls.append((tuple(args[0].shape), tuple(args[1].shape),
                            tuple(args[0].stride()), tuple(args[1].stride()), tuple(args[2].stride()),
                            None if mask is None else (str(mask.dtype), tuple(mask.shape)),
                            kwargs.get('is_causal'), kwargs.get('enable_gqa', False)))
                        return sdpa(*args, **kwargs)
                    with patch('torch.nn.functional.scaled_dot_product_attention', side_effect=record):
                        with capture_logits(model) as actual:
                            generated, stats = video_fastv_greedy(model, prepared, 8, set(), FastVConfig(retention, 1), True)
                        production_calls = Counter(calls)
                        calls.clear()
                        selected = unpack_indices(stats['selected_positions']) if retention < 1 else None
                        reference = reconstructed_prefix_reference(model, prepared, indices=selected,
                            tokens=generated[0, :7].tolist())
                    self.assertEqual(production_calls, Counter(calls))
                    if selected is not None:
                        self.assertEqual(selected, reference_selection(reference['scores'], m[0], retention))
                        if count == 1167:
                            self.assertEqual(reference['query_shapes_by_layer'][2], [512, 115, *([1] * 7)])
                    for a, b in zip(actual, reference['logits'], strict=True):
                        torch.testing.assert_close(a, b, rtol=0, atol=0)

    @torch.inference_mode()
    def test_independent_full_prefix_and_score_reference_match_native_sdpa_dispatch(self):
        from evaluation.tests.check_video_fastv_w8 import capture_logits
        sdpa = torch.nn.functional.scaled_dot_product_attention
        model = tiny_model().bfloat16()
        h, p, m, d = features()
        prepared = h.bfloat16(), p, m, [level.bfloat16() for level in d]
        def signature(calls):
            return [(tuple(c.args[0].shape), tuple(c.args[1].shape),
                c.kwargs['attn_mask'] is None, c.kwargs['is_causal'],
                c.kwargs.get('enable_gqa', False)) for c in calls]
        with patch('torch.nn.functional.scaled_dot_product_attention', wraps=sdpa) as forward:
            with capture_logits(model) as logits:
                decoder_greedy_chunked(model, prepared, 1, set(), True)
            native = signature(forward.call_args_list)
            forward.reset_mock()
            expected = full_prefix_reference(model, prepared)
            self.assertEqual(native, signature(forward.call_args_list))
            torch.testing.assert_close(logits[0], expected, rtol=.01, atol=.01)
            forward.reset_mock()
            score_layer_inputs(model, prepared, 1)
            self.assertEqual(native[:1], signature(forward.call_args_list))

    @torch.inference_mode()
    def test_bf16_noop_matches_native_sdpa_dispatch_across_chunk_boundaries(self):
        # Equivalent causal patterns can select different SDPA/GQA arithmetic.
        # Exercise actual native forward, not a duplicate of our mask builder.
        from evaluation.tests.check_video_fastv_w8 import capture_logits, check_generated
        sdpa = torch.nn.functional.scaled_dot_product_attention
        model = tiny_model().bfloat16()
        model.config.text_config.max_position_embeddings = 2048
        for count in (511, 512, 513, 1023, 1024, 1025):
            with self.subTest(count=count):
                h, p, m, d = features(count)
                prepared = h.bfloat16(), p, m, [level.bfloat16() for level in d]
                calls = []
                def record(*args, **kwargs):
                    mask = kwargs.get('attn_mask')
                    if mask is not None:
                        q, k = args[0].shape[-2], args[1].shape[-2]
                        allowed = torch.arange(k)[None, :] <= torch.arange(q)[:, None] + k - q
                        torch.testing.assert_close(mask[0, 0] if mask.dtype == torch.bool else mask[0, 0] == 0,
                            allowed, rtol=0, atol=0)
                    calls.append((tuple(args[0].shape), tuple(args[1].shape), tuple(args[2].shape),
                        None if mask is None else (str(mask.dtype), tuple(mask.shape)),
                        kwargs.get('is_causal'), kwargs.get('enable_gqa', False)))
                    return sdpa(*args, **kwargs)
                with patch('torch.nn.functional.scaled_dot_product_attention', side_effect=record):
                    with capture_logits(model) as native_logits:
                        native, _ = decoder_greedy_chunked(model, prepared, 8, set(), True)
                    native_calls = Counter(calls)
                    calls.clear()
                    with capture_logits(model) as adapted_logits:
                        adapted, _ = video_fastv_greedy(model, prepared, 8, set(), FastVConfig(1., 1), True)
                # Two-stage execution changes call order, never the per-shape dispatch.
                self.assertEqual(native_calls, Counter(calls))
                self.assertTrue(check_generated(native, adapted, native_logits, adapted_logits)['passed'])

    @torch.inference_mode()
    def test_bf16_real_video_encoder_and_worker_paths_restore_hooks(self):
        from evaluation.protocols.postquant_video_worker import streamed_vision, measured_once
        from evaluation.protocols.token_reduction_runtime import prepare_features
        from evaluation.protocols.video_memory_runtime import host_features
        model = tiny_model().bfloat16()
        model.generation_config.eos_token_id = 127
        ids = torch.tensor([[1, 122, 121, 121, 121, 121, 123, 5,
                             122, 121, 121, 121, 121, 123, 6, 4]])
        inputs = dict(input_ids=ids, attention_mask=torch.ones_like(ids),
            mm_token_type_ids=(ids == 121).long() * 2, video_grid_thw=torch.tensor([[2, 4, 4]]),
            pixel_values_videos=torch.randn(32, 3 * 2 * 16 * 16).bfloat16(),
            _video_adaptation=dict(temporal_groups=2))
        expected = host_features(prepare_features(model, inputs))
        original = model.model.get_video_features
        with streamed_vision(model):
            actual = host_features(prepare_features(model, inputs))
            for a, b in zip([*actual[:3], *actual[3]], [*expected[:3], *expected[3]], strict=True):
                torch.testing.assert_close(a, b, rtol=.01, atol=.01)
            baseline, _ = measured_once(model, inputs, 'baseline', 4, fixed=True)
            noop, _ = measured_once(model, inputs, 'fastv', 4, fixed=True, retention=1.)
            self.assertTrue(torch.equal(baseline, noop))
            _, stats = measured_once(model, inputs, 'fastv', 4, fixed=True)
            self.assertEqual(stats['decoder_layer_visual_tokens'], [8, 8, 4, 4])
            self.assertEqual(sum(stats['retained_visual_tokens_by_temporal_group']), 4)
        self.assertEqual(model.model.get_video_features, original)
        with self.assertRaisesRegex(RuntimeError, 'injected'):
            with streamed_vision(model):
                raise RuntimeError('injected')
        self.assertEqual(model.model.get_video_features, original)
        with torch.autocast('cpu', dtype=torch.float16), self.assertRaisesRegex(RuntimeError, 'FP16'):
            ChunkedStaticFastV(model, actual, FastVConfig(.5, 1), cap=4)

    def test_offset_masks_and_lossless_selection(self):
        for prefix in (0, 1, 512):
            for n in (1, 2, 5):
                mask = offset_causal_mask(n, prefix, device='cpu', dtype=torch.float32)
                for i in range(n):
                    for j in range(prefix + n):
                        allowed = mask is None or mask[0, 0, i, j] == 0
                        self.assertEqual(bool(allowed), j <= prefix + i)
        for n in (1, 7, 8, 9, 131072):
            ids = list(range(0, n, 3))
            receipt = pack_indices(ids, n)
            self.assertEqual(unpack_indices(receipt), ids)
            bad = dict(receipt, count=receipt['count'] + 1)
            with self.assertRaises(ValueError):
                unpack_indices(bad)
        for bad in ([2, 1], [0, 0], [-1], [9]):
            with self.assertRaises(ValueError):
                pack_indices(bad, 9)

    @torch.inference_mode()
    def test_noop_native_and_full_prefix_logits_for_every_decode(self):
        for backend in ('eager', 'sdpa'):
            model, prepared = tiny_model(backend), features()
            for chunk in (1, 2, 4, 8, 19, 512):
                state = ChunkedStaticFastV(model, prepared, FastVConfig(1., 1), chunk_size=chunk,
                    cap=4, require_bf16=False)
                actual = state.prefill()
                forced = []
                for step in range(4):
                    expected = full_prefix_reference(model, prepared, tokens=forced)
                    torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-6)
                    if step < 3:
                        forced.append(10 + step)
                        actual = state.decode(model.model.get_input_embeddings()(torch.tensor([[forced[-1]]])))
                self.assertEqual(state.cache_history[-1], [22] * 4)
                self.assertEqual(state.selection_calls, 0)
                native, _ = decoder_greedy_chunked(model, prepared, 4, set(), True, chunk_size=chunk)
                adapted, _ = video_fastv_greedy(model, prepared, 4, set(), FastVConfig(1., 1), True,
                    chunk_size=chunk, require_bf16=False)
                self.assertTrue(torch.equal(native, adapted))

    @torch.inference_mode()
    def test_global_scores_reference_and_pruned_cache_replay(self):
        for backend in ('eager', 'sdpa'):
            for layer in (0, 1, 2):
                model, prepared = tiny_model(backend), features()
                before = [x.clone() for x in [*prepared[:3], *prepared[3]]]
                state = ChunkedStaticFastV(model, prepared, FastVConfig(.5, layer), chunk_size=3,
                    cap=4, require_bf16=False)
                actual = state.prefill()
                normalized, rope = score_layer_inputs(model, prepared, layer)
                scores = final_query_scores(model.model.language_model.layers[layer].self_attn, normalized, rope)
                torch.testing.assert_close(state.scores, scores, rtol=1e-5, atol=1e-7)
                self.assertEqual(state.indices.tolist(), retained_indices(scores, prepared[2][0], .5).tolist())
                forced = []
                for step in range(4):
                    expected = full_prefix_reference(model, prepared, indices=state.indices,
                        score_layer=layer, tokens=forced)
                    torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-6)
                    if step < 3:
                        forced.append(11 + step)
                        actual = state.decode(model.model.get_input_embeddings()(torch.tensor([[forced[-1]]])))
                record = state.telemetry()
                self.assertEqual(record['selection_calls'], 1)
                self.assertEqual(unpack_indices(record['selected_positions']), state.indices.tolist())
                self.assertEqual(record['final_kv_tokens_by_layer'],
                    [19 + 3] * (layer + 1) + [len(state.indices) + 3] * (3 - layer))
                self.assertEqual(record['final_kv_bytes'], sum(record['final_kv_bytes_by_layer']))
                for old, now in zip(before, [*prepared[:3], *prepared[3]]):
                    torch.testing.assert_close(old, now, rtol=0, atol=0)

    @torch.inference_mode()
    def test_one_token_prefill_tail_real_chunk_boundaries_and_repeat(self):
        model = tiny_model()
        model.config.text_config.max_position_embeddings = 2048
        for count in (511, 512, 513, 1023, 1024, 1025):
            prepared = features(count)
            state = ChunkedStaticFastV(model, prepared, FastVConfig(.5, 1), cap=2, require_bf16=False)
            actual = state.prefill()
            expected = full_prefix_reference(model, prepared, indices=state.indices)
            torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-6)
            self.assertEqual(state.selection_calls, 1)
            self.assertEqual(state.cache_history[0][:2], [count, count])
        prepared = features(13)
        a, sa = video_fastv_greedy(model, prepared, 3, set(), FastVConfig(.5, 1), True,
            chunk_size=4, require_bf16=False)
        b, sb = video_fastv_greedy(model, prepared, 3, set(), FastVConfig(.5, 1), True,
            chunk_size=4, require_bf16=False)
        self.assertTrue(torch.equal(a, b))
        self.assertEqual(sa['selected_positions'], sb['selected_positions'])
        first = int(a[0, 0])
        out, _ = video_fastv_greedy(model, prepared, 3, {first}, FastVConfig(.5, 1),
            chunk_size=4, require_bf16=False)
        self.assertEqual(out.numel(), 1)

    @torch.inference_mode()
    def test_guards_and_fixed_subset_text_preservation(self):
        model, prepared = tiny_model(), features()
        for bad in (0, -1, True, 513):
            with self.assertRaises(ValueError):
                ChunkedStaticFastV(model, prepared, FastVConfig(.5, 1), chunk_size=bad, require_bf16=False)
        with self.assertRaisesRegex(ValueError, 'BF16'):
            ChunkedStaticFastV(model, prepared, FastVConfig(.5, 1))
        for cap in (0, True, 2048):
            with self.assertRaises(ValueError):
                validate_features(model, prepared, cap, require_bf16=False)
        fp16 = (prepared[0].half(), prepared[1], prepared[2], [x.half() for x in prepared[3]])
        with self.assertRaisesRegex(RuntimeError, 'FP16'):
            validate_features(model, fp16, 2, require_bf16=False)
        state = ChunkedStaticFastV(model, prepared, FastVConfig(.5, 1), require_bf16=False)
        with self.assertRaises(ValueError):
            state.prefill(fixed_indices=torch.arange(6))
        ids = torch.tensor([[1, 121, 121, 3, 121, 121, 2]])
        inputs = dict(input_ids=ids, video_grid_thw=torch.tensor([[2, 2, 4]]),
                      pixel_values_videos=torch.zeros(16, 3 * 2 * 16 * 16))
        validate_video_inputs(model, inputs)
        for change in [dict(pixel_values=torch.zeros(1)), dict(video_grid_thw=torch.tensor([[3, 2, 4]])),
                       dict(attention_mask=torch.zeros_like(ids))]:
            with self.assertRaises(ValueError):
                validate_video_inputs(model, dict(inputs, **change))


if __name__ == '__main__':
    unittest.main()
