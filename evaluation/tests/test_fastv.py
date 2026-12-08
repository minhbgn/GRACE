"""CPU contracts using randomly initialized Qwen3-VL; no weights or datasets."""
import sys
from pathlib import Path
import unittest
from unittest.mock import patch
import tempfile
import json

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from evaluation.protocols.fastv_runtime import (
    FastVConfig, StaticFastV, fastv_greedy, final_query_scores,
    gather_sequence, retained_indices,
    validate_fastv_inputs,
)
from evaluation.protocols.token_reduction_runtime import prepare_features, decoder_greedy


def tiny_model(backend='sdpa'):
    from transformers import Qwen3VLConfig, Qwen3VLForConditionalGeneration
    config = Qwen3VLConfig(text_config=dict(vocab_size=128, hidden_size=32,
        intermediate_size=64, num_hidden_layers=4, num_attention_heads=4,
        num_key_value_heads=2, head_dim=8, max_position_embeddings=1024,
        rope_parameters=dict(rope_type='default', rope_theta=10000, mrope_section=[1, 1, 2])),
        vision_config=dict(depth=3, hidden_size=32, intermediate_size=64, num_heads=4,
            patch_size=16, temporal_patch_size=2, spatial_merge_size=2,
            out_hidden_size=32, deepstack_visual_indexes=[0, 1, 2]),
        image_token_id=120, video_token_id=121, vision_start_token_id=122, vision_end_token_id=123)
    config._attn_implementation = backend
    torch.manual_seed(42)
    return Qwen3VLForConditionalGeneration(config).eval()


def image_inputs():
    ids = torch.tensor([[1, 122, 120, 120, 120, 120, 123, 3, 4]])
    return dict(input_ids=ids, attention_mask=torch.ones_like(ids),
        mm_token_type_ids=(ids == 120).long(), image_grid_thw=torch.tensor([[1, 4, 4]]),
        pixel_values=torch.randn(16, 3 * 2 * 16 * 16))


class SelectionTests(unittest.TestCase):
    def test_order_rounding_ties_text_and_small_counts(self):
        mask = torch.tensor([False, True, True, True, True, True, False])
        scores = torch.tensor([0., 1., 3., 3., 2., 0., 0.])
        self.assertEqual(retained_indices(scores, mask, .5).tolist(), [0, 2, 3, 6])  # round(2.5)=2
        self.assertEqual(retained_indices(scores, mask, .01).tolist(), [0, 2, 6])
        self.assertEqual(retained_indices(scores, mask, 1).tolist(), list(range(7)))
        self.assertEqual(retained_indices(scores, mask & False, .5).tolist(), list(range(7)))
        for ratio in (0, -1, 2, float('nan')):
            with self.assertRaises(ValueError):
                retained_indices(scores, mask, ratio)
        with self.assertRaises(ValueError):
            retained_indices(scores * float('nan'), mask, .5)

    def test_identity_and_pending_deepstack_alignment(self):
        hidden = torch.arange(56.).reshape(1, 7, 8)
        positions = torch.arange(7).expand(3, 1, 7).clone()
        positions[1] *= 3
        mask = torch.tensor([[False, True, True, True, True, False, False]])
        deep = [hidden[mask] * 2, hidden[mask] * 3]
        ids = torch.tensor([0, 2, 4, 5, 6])
        h, p, m, d = gather_sequence(hidden, positions, mask, deep, ids)
        torch.testing.assert_close(h[~m], hidden[~mask], rtol=0, atol=0)
        torch.testing.assert_close(p, positions[..., ids], rtol=0, atol=0)
        torch.testing.assert_close(d[0], h[m] * 2, rtol=0, atol=0)
        torch.testing.assert_close(d[1], h[m] * 3, rtol=0, atol=0)


class QwenFastVTests(unittest.TestCase):
    @torch.inference_mode()
    def test_selected_query_matches_full_eager_attention(self):
        model = tiny_model('eager')
        layer = model.model.language_model.layers[1]
        attention = layer.self_attn
        hidden = layer.input_layernorm(torch.randn(1, 11, 32))
        positions = torch.arange(11).expand(3, 1, 11).clone()
        positions[1, :, 2:6] = torch.tensor([2, 2, 3, 3])
        rope = model.model.language_model.rotary_emb(hidden, positions)
        # The actual attention forward supplies the independent full-matrix
        # reference, including native Q/K projection/norm/RoPE/GQA.
        mask = torch.full((1, 1, 11, 11), torch.finfo(hidden.dtype).min).triu(1)
        _, expected = attention(hidden, position_embeddings=rope, attention_mask=mask)
        actual = final_query_scores(attention, hidden, rope)
        torch.testing.assert_close(actual, expected.mean(1)[0, -1], rtol=1e-6, atol=1e-7)
        self.assertAlmostEqual(float(actual.sum()), 1., places=6)

    @torch.inference_mode()
    def test_full_retention_logits_and_greedy_match_native(self):
        for backend in ('eager', 'sdpa'):
            model = tiny_model(backend)
            inputs = image_inputs()
            features = prepare_features(model, inputs)
            expected = model(**inputs, use_cache=True).logits[:, -1:]
            state = StaticFastV(model, features, FastVConfig(1., 1))
            actual = state.forward()
            torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-6)
            reference, _ = decoder_greedy(model, features, 5, set(), fixed=True)
            generated, stats = fastv_greedy(model, features, 5, set(), FastVConfig(1., 1), fixed=True)
            self.assertTrue(torch.equal(reference, generated))
            self.assertEqual(stats['selection_calls'], 0)
            self.assertEqual(stats['final_kv_tokens_by_layer'], [13] * 4)

    @torch.inference_mode()
    def test_cache_decode_matches_fixed_subset_uncached_replay(self):
        for score_layer in (0, 1, 2):  # pruning before and after pending DeepStack
            model = tiny_model()
            features = prepare_features(model, image_inputs())
            state = StaticFastV(model, features, FastVConfig(.5, score_layer))
            logits = state.forward()
            keep = state.indices.clone()
            embeds, positions, mask, deep = features
            for step in range(4):
                token = logits.argmax(-1)
                next_embed = model.model.get_input_embeddings()(token)
                embeds = torch.cat((embeds, next_embed), dim=1)
                next_pos = torch.full((3, 1, 1), state.next_position + step, dtype=torch.long)
                positions = torch.cat((positions, next_pos), dim=-1)
                mask = torch.cat((mask, torch.zeros((1, 1), dtype=torch.bool)), dim=1)
                keep = torch.cat((keep, torch.tensor([embeds.shape[1] - 1])))
                replay = StaticFastV(model, (embeds, positions, mask, deep), FastVConfig(.5, score_layer))
                expected = replay.forward(use_cache=False, fixed_indices=keep)
                logits = state.forward(next_embed)
                torch.testing.assert_close(logits, expected, rtol=1e-5, atol=1e-6)
            self.assertEqual(state.selection_calls, 1)
            self.assertEqual(state.cache_history[-1], [13] * (score_layer + 1) + [11] * (3 - score_layer))

    @torch.inference_mode()
    def test_request_reset_no_visual_and_configuration_guards(self):
        model = tiny_model()
        features = prepare_features(model, image_inputs())
        a, sa = fastv_greedy(model, features, 3, set(), FastVConfig(.5, 1), fixed=True)
        b, sb = fastv_greedy(model, features, 3, set(), FastVConfig(.5, 1), fixed=True)
        self.assertTrue(torch.equal(a, b))
        self.assertEqual(sa['retained_original_positions'], sb['retained_original_positions'])
        text = prepare_features(model, {'input_ids': torch.tensor([[1, 2, 3]])})
        generated, stats = fastv_greedy(model, text, 3, set(), FastVConfig(.5, 1), fixed=True)
        self.assertEqual(stats['selection_calls'], 0)
        self.assertEqual(stats['decoder_layer_visual_tokens'], [0] * 4)
        for layer in (-1, 3, 10):
            with self.assertRaises(ValueError):
                StaticFastV(model, features, FastVConfig(.5, layer))
        with self.assertRaises(ValueError):
            fastv_greedy(model, features, 0, set(), FastVConfig(.5, 1))
        with self.assertRaises(ValueError):
            StaticFastV(model.train(), features, FastVConfig(.5, 1))

    @torch.inference_mode()
    def test_input_contract_rejects_video_padding_multi_image_and_batch(self):
        model = tiny_model()
        inputs = image_inputs()
        validate_fastv_inputs(model, inputs)
        for bad in (
            dict(inputs, attention_mask=inputs['attention_mask'] * 0),
            dict(inputs, input_ids=inputs['input_ids'].repeat(2, 1)),
            dict(inputs, image_grid_thw=torch.tensor([[1, 4, 4], [1, 4, 4]])),
            dict(inputs, pixel_values_videos=torch.zeros(1)),
            dict(inputs, pixel_values=None),
        ):
            with self.assertRaises(ValueError):
                validate_fastv_inputs(model, bad)

    @torch.inference_mode()
    def test_evaluator_adapter_preserves_layer_counts_and_logs_failures(self):
        from evaluation.protocols.token_reduction_runtime import MeasuredGenerator
        model = tiny_model()
        job = dict(model='qat_w8', method='fastv', retention=.5, w8_runtime='reference',
            policy=dict(max_new_tokens=3, profile_samples=0, profile_tokens=3, fastv_score_layer=1))
        with tempfile.TemporaryDirectory() as tmp, \
                patch('torch.cuda.synchronize'), patch('torch.cuda.reset_peak_memory_stats'), \
                patch('torch.cuda.max_memory_allocated', return_value=0):
            generator = MeasuredGenerator(model, job, tmp, {'fused_calls': 0})
            inputs = image_inputs()
            generated = generator(**inputs, max_new_tokens=3)
            record = json.loads((Path(tmp) / 'telemetry.jsonl').read_text())
            self.assertEqual(generated.shape[1], inputs['input_ids'].shape[1] + record['output_text_tokens'])
            self.assertEqual(record['decoder_layer_visual_tokens'], [4, 4, 2, 2])
            self.assertEqual(record['input_visual_tokens'], 2)
            self.assertEqual(record['prefill_token_layer_workload'], 32)
            self.assertEqual(record['selection_calls'], 1)
            self.assertEqual(json.loads((Path(tmp) / 'status.json').read_text())['stage'], 'request_complete')
            with self.assertRaisesRegex(ValueError, 'video'):
                generator(**dict(inputs, pixel_values_videos=torch.zeros(1)))
            error = json.loads((Path(tmp) / 'errors.jsonl').read_text())
            self.assertEqual(error['index'], 1)
            self.assertEqual(error['error_type'], 'ValueError')


if __name__ == '__main__':
    torch.set_num_threads(1)
    unittest.main()
