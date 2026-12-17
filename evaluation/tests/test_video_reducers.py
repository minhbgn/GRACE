"""CPU global multispan replay, packing receipts and video interruption recovery."""
import copy
import gzip
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import torch
from transformers import Qwen3VLForConditionalGeneration

from evaluation.audits.export_postquant_images import video_rows
from evaluation.audits.export_postquant_static import numeric_shards
from evaluation.protocols import postquant_images as p, postquant_videos as v
from evaluation.protocols.feature_selectors import density_clusters, select_raters
from evaluation.protocols.postquant_video_worker import streamed_vision
from evaluation.protocols.video_reducers import cluster_tiled, measured_video, raters_for_video, video_generate
from evaluation.tests.check_video_reducers import adapter_checks, check_vision
from evaluation.tests.test_fastv import tiny_model
from evaluation.tests.test_video_fastv import features
from evaluation.workers.postquant_videos import Journal


class VideoReducers(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.manual_seed(6)
        cfg = tiny_model().config
        cfg.text_config.num_hidden_layers = 28
        cls.model = Qwen3VLForConditionalGeneration(cfg).eval().bfloat16()
        cls.model.generation_config.eos_token_id = 127
        cls.policy = p.read(p.EXP/'feature_reduction.json')

    @torch.inference_mode()
    def test_dynamic_matches_fastv_uncached_last_query_topk(self):
        """FastV HF fastv_forward, K=2, with visual IDs spanning multiple video frames."""
        from evaluation.tests.video_fastv_checks import extend_prefix, score_layer_inputs, full_prefix_reference
        model = tiny_model('eager')
        f = features(83)
        visual = f[2][0].nonzero().flatten()
        for drop in (.9, .5):
            ids = []
            def check(step, state, logits):
                prefix = extend_prefix(model, f, ids)
                hidden, rope = score_layer_inputs(model, prefix, 1)
                n = hidden.shape[1]
                causal = torch.full((1, 1, n, n), torch.finfo(hidden.dtype).min).triu(1)
                _, attention = model.model.language_model.layers[1].self_attn(
                    hidden, position_embeddings=rope, attention_mask=causal)
                scores = attention.mean(1)[0, -1]
                torch.testing.assert_close(state.scores, scores, rtol=1e-5, atol=1e-7)
                k = round(len(visual) * (1-drop))
                ranked = scores[visual].topk(k+1)
                self.assertGreater(ranked.values[k-1], ranked.values[k])  # Exclude ambiguous ties.
                text = (~prefix[2][0]).nonzero().flatten()
                keep = torch.cat((text, visual[ranked.indices[:k]])).sort().values
                self.assertEqual(keep.tolist(), state.indices.tolist())
                expected = full_prefix_reference(model, prefix, indices=keep)
                torch.testing.assert_close(logits, expected, rtol=1e-5, atol=1e-6)
                ids.append(expected.argmax(-1).item())
            tokens, _ = video_generate(model, f, 'dynamic_fastv', 32, set(), self.policy,
                retention=round(1-drop, 1), fixed=True, chunk_size=17, require_bf16=False, observe=check)
            self.assertEqual(tokens.tolist(), [ids])

    @torch.inference_mode()
    def test_dynamic_append_matches_fresh_prefix_across_chunk_boundary(self):
        from evaluation.tests.video_fastv_checks import extend_prefix
        from evaluation.protocols.video_fastv_runtime import ChunkedStaticFastV
        h, pos, mask, deep = features(511)
        f = h.bfloat16(), pos, mask, [d.bfloat16() for d in deep]
        original = copy.deepcopy(f)
        for ratio in (.1, .5):
            ids, pointers = [], set()
            def observe(step, state, logits):
                fresh = extend_prefix(self.model, f, ids)
                torch.testing.assert_close(state.features, fresh, rtol=0, atol=0)
                if step:
                    pointers.add(state.features[0].data_ptr())
                reference = ChunkedStaticFastV(self.model, fresh, state.config, cap=5-step)
                torch.testing.assert_close(logits, reference.prefill(), rtol=0, atol=0)
                self.assertEqual(state.indices.tolist(), reference.indices.tolist())
                ids.append(logits.argmax(-1).item())
            tokens, trace = video_generate(self.model, f, 'dynamic_fastv', 5, set(), self.policy,
                                           retention=ratio, fixed=True, observe=observe)
            self.assertEqual(tokens.tolist(), [ids])
            self.assertEqual(len(pointers), 1)
            self.assertEqual(trace['final_kv_bytes'], 0)
            self.assertEqual(trace['prefix_evaluations'], 5)
            torch.testing.assert_close(f, original, rtol=0, atol=0)

    @torch.inference_mode()
    def test_gate_full_schedule_independent_dense_reference(self):
        h,pos,m,d = features(83)
        f = h.bfloat16(),pos,m,[x.bfloat16() for x in d]
        original = copy.deepcopy(f)
        n = int(m.sum())
        for method in p.METHODS:
            with self.subTest(method=method):
                checks,t = adapter_checks(self.model,f,self.policy,method,7,chunk=10)
                self.assertEqual([c['greedy_exact'] for c in checks],[True,True])
                v.validate_generation(method,t,n,83-n,3,7,kv_bytes=64,chunk=10)
                if method == 'dynamic_fastv':
                    self.assertGreater(sum(t['reentered_visual_tokens_by_step']),0)
                    t['temporary_kv_tokens_by_step'][1][2] += 1
                elif method == 'dart':
                    t['selection_events'][0]['per_pivot_quota'] += 1
                elif method == 'sparsevlm':
                    t['selection_events'][0]['recycled_groups'][0][1].append(0)
                else:
                    t['final_kv_bytes'] += 1
                with self.assertRaises(ValueError):
                    v.validate_generation(method,t,n,83-n,3,7,kv_bytes=64,chunk=10)
        torch.testing.assert_close(f,original,atol=0,rtol=0)

    @torch.inference_mode()
    def test_real_encoder_temporal_spans_ragged_tail_and_eos(self):
        ids = torch.tensor([[1,122,121,121,121,121,123,5,122,121,121,121,121,123,*([6]*498),4]])
        inputs = dict(input_ids=ids,attention_mask=torch.ones_like(ids),mm_token_type_ids=(ids==121).long()*2,
            video_grid_thw=torch.tensor([[2,4,4]]),pixel_values_videos=torch.randn(32,1536).bfloat16(),
            _video_adaptation=dict(temporal_groups=2))
        with streamed_vision(self.model):
            for method in p.METHODS:
                tokens,t = measured_video(self.model,inputs,method,2,self.policy,fixed=True)
                self.assertEqual(tuple(tokens.shape),(1,2))
                v.validate_generation(method,t,8,505,2,2,kv_bytes=64)
        model = tiny_model()
        f = features()
        for method,groups,cap in [('bad',1,3),('dart',4,1),('dynamic_fastv',1,0)]:
            with self.assertRaises(ValueError):
                video_generate(model,f,method,cap,set(),self.policy,groups=groups,require_bf16=False)
        tokens,t = video_generate(model,f,'dynamic_fastv',4,set(range(128)),self.policy,require_bf16=False)
        self.assertEqual(t['prefix_evaluations'],1)

    @staticmethod
    def vision_inputs(groups, height, width, suffix=15):
        span = [6]*9 + [122] + [121]*(height*width//4) + [123,7]
        ids = torch.tensor([[1] + span*groups + [5]*suffix])
        return dict(input_ids=ids,attention_mask=torch.ones_like(ids),mm_token_type_ids=(ids==121).long()*2,
                    video_grid_thw=torch.tensor([[groups,height,width]]),
                    pixel_values_videos=torch.randn(groups*height*width,1536))

    @torch.inference_mode()
    def test_fractional_gate_and_static_and_dynamic_video(self):
        from evaluation.tests.check_video_reducers import static_video_check, check_priority_storage
        from evaluation.protocols.postquant_video_worker import measured_once
        from evaluation.protocols.token_reduction_runtime import prepare_features
        inputs = self.vision_inputs(7,4,8)
        inputs['_video_adaptation'] = dict(temporal_groups=7)
        with streamed_vision(self.model):
            features = prepare_features(self.model,inputs)
            _, dense = measured_once(self.model,inputs,'baseline',3,fixed=True,retention=1.)
        n = int(features[2].sum())
        text = features[0].shape[1] - n
        v.validate_static('baseline',dense,n,text,3,7,1.,kv_bytes=64)
        for ratio in (.1, .333):
            static = static_video_check(self.model,inputs,features,ratio)
            v.validate_static('fastv',static['trace'],n,text,3,7,ratio,kv_bytes=64)
            for method in p.METHODS:
                with self.subTest(method=method,ratio=ratio):
                    _,t = adapter_checks(self.model,features,self.policy,method,7,ratio=ratio)
                    v.validate_generation(method,t,n,text,3,7,retention=ratio,kv_bytes=64)
                    with self.assertRaises(ValueError):
                        v.validate_generation(method,t,n,text,3,7,retention=.5,kv_bytes=64)
                    if method.startswith('sparsevlm'):
                        check_priority_storage(self.model,features,self.policy,method,7,t,ratio=ratio)
                    if method == 'dynamic_fastv':
                        self.assertEqual(t['selected_visual_ids_by_step'][0],static['trace']['selected_visual_ids'])
                    with streamed_vision(self.model):
                        _,measured = measured_video(self.model,inputs,method,3,self.policy,fixed=True,retention=ratio)
                    self.assertEqual(t['decoder_layer_visual_tokens'],measured['decoder_layer_visual_tokens'])

    @torch.inference_mode()
    def test_all_image_arms_and_ratio_gate(self):
        from evaluation.tests.check_video_reducers import image_checks
        from evaluation.protocols.token_reduction_runtime import prepare_features, decoder_greedy
        from evaluation.protocols.fastv_runtime import FastVConfig, fastv_greedy
        from evaluation.protocols.dynamic_fastv_runtime import dynamic_fastv_greedy
        from evaluation.protocols.feature_reduction_runtime import feature_greedy
        from evaluation.protocols.feature_selectors import config_from_policy
        ids = torch.tensor([[1,122,*([120]*90),123,5,3,2,7,9]])
        data = dict(input_ids=ids,attention_mask=torch.ones_like(ids),mm_token_type_ids=(ids==120).long(),
                    image_grid_thw=torch.tensor([[1,18,20]]),pixel_values=torch.randn(360,1536))
        features = prepare_features(self.model,data)
        f = dict(retention=.1, policy=dict(feature_reduction=self.policy, w8_gate_sha256='w8',
                 fastv_score_layer=1, optimized_prefill=True), fixture_sha256='image')
        counter = dict(fused_calls=0)
        def count(*_):
            counter['fused_calls'] += 1
        hook = self.model.lm_head.register_forward_hook(count)
        try:
            fastv,images = image_checks(self.model,counter,f,data)
        finally:
            hook.remove()
        gate = dict(status='passed',binding=v.binding(f),retention=.1,images=images,fastv=fastv,
                    bf16=dict(runtime='BF16',fused_calls=0,converted_modules=0,image_steps=3,video_steps=0),
                    environment=p.read(p.SMOKE/'gate.json')['environment'])
        v.validate_gate(f,json.loads(json.dumps(gate)))
        for key in ('logits_exact', 'tokens_exact', 'trace_exact'):
            broken = copy.deepcopy(gate)
            broken['images']['optimized_prefill']['dart'][key] = False
            with self.assertRaisesRegex(ValueError, 'optimized image'):
                v.validate_gate(f, broken)
        missing = copy.deepcopy(gate)
        del missing['images']['optimized_prefill']['fastv']
        with self.assertRaisesRegex(ValueError, 'optimized image'):
            v.validate_gate(f, missing)
        with self.assertRaises(ValueError):
            v.validate_gate(dict(f,retention=.25),gate)
        for method in p.FOLLOWUP:
            dense = method == 'baseline'
            if dense:
                _,t = decoder_greedy(self.model,features,2,set(),True)
                t.update(input_visual_tokens=90,decoder_layer_visual_tokens=[90]*28)
            elif method in ('fastv','dynamic_fastv'):
                generate = fastv_greedy if method == 'fastv' else dynamic_fastv_greedy
                _,t = generate(self.model,features,2,set(),FastVConfig(.1,1),True)
            else:
                config = config_from_policy(method,.1,self.policy)
                _,t = feature_greedy(self.model,features,2,set(),config,True)
            t.update(index=3,original_input_visual_tokens=90,input_text_tokens=8,output_text_tokens=2,
                     fixed_output_profile_seconds=[],fixed_output_profile_tokens=32,model_seconds=1.,
                     fused_w8_calls=int(not dense),fused_int4_calls=0,peak_gpu_allocated_bytes=100,max_new_tokens=256)
            t.setdefault('decoder_token_layer_workload',sum(t['decoder_layer_visual_tokens'])+28*9)
            t.setdefault('decode_recompute_token_layer_workload',0)
            p.validate_trace(method,t,3,1. if dense else .1,dense=dense)
            with self.assertRaises(ValueError):
                p.validate_trace(method,t,3,.5)

    def test_native_vision_real_gate_geometry_and_corruption(self):
        from evaluation.protocols.w8_parity_diagnostics import precision_settings
        from evaluation.audits.export_postquant_static import curate
        model = tiny_model().bfloat16()
        model.config.text_config.max_position_embeddings = 2048
        original = model.model.get_video_features
        settings = precision_settings()
        features,report = check_vision(model,self.vision_inputs(7,18,36))
        self.assertEqual(features[0].shape,(1,1234,32))
        self.assertEqual(report['cross_shape_bf16'][0]['elements'],1234*32)
        self.assertEqual(original,model.model.get_video_features)
        self.assertEqual(settings,precision_settings())
        self.assertEqual(model.model.visual.dtype,torch.bfloat16)
        self.assertFalse(model.model.visual.patch_embed._forward_hooks)
        v.validate_vision(json.loads(json.dumps(curate(report))),width=32)
        for check in v.VISION_CHECKS:
            broken = copy.deepcopy(report)
            broken[check].pop()
            with self.assertRaisesRegex(ValueError,'DeepStack'):
                v.validate_vision(broken,width=32)
        for check in ('grouped_bf16','whole_bf16','cross_shape_fp32'):
            broken = copy.deepcopy(report)
            broken[check][2].update(max_abs=1.,passed=False,mismatched_elements=1)
            with self.assertRaisesRegex(ValueError,'Vision mismatch'):
                v.validate_vision(broken,width=32)
        with self.assertRaisesRegex(ValueError,'identity or layout'):
            v.validate_vision(dict(native_features_match=True))

    def test_stream_reordering_cannot_be_explained_by_native_shape_drift(self):
        from evaluation.protocols import video_memory_runtime as memory
        stream = memory.stream_video_features
        def reordered(*args):
            output = stream(*args)
            output.pooler_output = (output.pooler_output[0].flip(0),)
            return output
        with patch.object(memory,'stream_video_features',reordered):
            _,report = check_vision(self.model,self.vision_inputs(2,4,4))
        with self.assertRaisesRegex(ValueError,'grouped_bf16 tensor 0'):
            v.validate_vision(report,grid=(2,4,4),width=32,text=40)

    def test_shape_effect_requires_native_and_fp32_confirmation(self):
        # A controlled BF16-only batch effect distinguishes the old failing
        # comparison from a corrupt adapter. This is not a CUDA reproduction.
        visual = self.model.model.visual
        def change(module, args, out):
            if out.dtype == torch.bfloat16 and len(out) == 8:
                return out + 1
        handle = visual.merger.register_forward_hook(change)
        try:
            _,report = check_vision(self.model,self.vision_inputs(2,4,4))
        finally:
            handle.remove()
        self.assertFalse(report['cross_shape_bf16'][0]['passed'])
        v.validate_vision(report,grid=(2,4,4),width=32,text=40)
        report['stages'][-1].update(max_abs=0.,different=0)
        with self.assertRaisesRegex(ValueError,'Native merger'):
            v.validate_vision(report,grid=(2,4,4),width=32,text=40)

    def test_tiles_global_ties_and_raters(self):
        for x in (torch.randn(280,8),torch.ones(280,8)):
            _,centers,groups = density_clusters(x,8)
            a,b = cluster_tiled(x,8,tile=37)
            self.assertTrue(torch.equal(a,centers) and torch.equal(b,groups))
        hidden = torch.randn(1120,32)
        mask = torch.arange(len(hidden))%3 != 0
        mask[-32:] = False
        raters = raters_for_video(hidden,mask,'cpu')
        self.assertTrue(torch.equal(raters,select_raters(hidden,mask)))
        self.assertGreater(int(raters.min()),int(mask.nonzero().max()))

    def test_video_restore_mixed_gpus_and_private_export(self):
        meta = dict(adaptation=dict(requested_method='dynamic_fastv',requested_retention=.5))
        controls = [dict(index=i,baseline_sampling_identity=v.sampling(meta)) for i in range(2)]
        job = dict(protocol_identity='frozen',suite='tempcompass',method='dynamic_fastv',retention=.5,
                   video_manifest=dict(population_count=2),gpu='4',gpu_uuid_sha256=p.digest('4'))
        with TemporaryDirectory() as tmp, patch.object(v,'controls',return_value=controls), \
                patch.object(v,'validate_trace'):
            folder = Path(tmp)
            for i,gpu in enumerate(('4','1')):
                job.update(gpu=gpu,gpu_uuid_sha256=p.digest(gpu))
                attempt = folder/f'attempt_{i}'
                attempt.mkdir()
                with (attempt/'private.jsonl').open('xb') as stream:
                    journal = Journal(attempt,job,stream)
                    self.assertEqual(len(journal.saved),i)
                    trace = dict(index=i,source_index=i,question_identity=p.digest(i),expansion_weight=1,
                        generated_token_ids=[7]*65,output_text_tokens=65,sampling_identity=p.digest(meta),
                        selected_visual_ids_by_step=list(range(65)),baseline_sampling_identity=v.sampling(meta))
                    journal.persist('private reply',trace,meta)
                    if not i:
                        stream.write(b'torn')
            merged = [journal.saved[0][1],trace]
            journal.validate(job,merged,28)
            self.assertEqual([t['physical_gpu'] for t in merged],[4,1])
            (attempt/'telemetry.jsonl').write_text(''.join(json.dumps(t)+'\n' for t in merged))
            (attempt/'scoring_numeric.jsonl').write_text(''.join(json.dumps(dict(t,correct=1))+'\n' for t in merged))
            done = dict(count=2,score_percent=100,population_estimates=dict(weighted_estimated_accuracy_percent=100))
            sidecars = {}
            rows = video_rows(folder,attempt,job,done,sidecars.__setitem__,Path('example'))
            data = gzip.decompress(next(iter(numeric_shards(rows,'test')))[1])
            self.assertNotIn(b'generated_token_ids',data)
            self.assertNotIn(b'private reply',data)
            self.assertEqual(len(sidecars),2)
            self.assertTrue(all(len(gzip.decompress(v).splitlines()) == 65 for v in sidecars.values()))

    def test_joint_cells_and_bad_gate(self):
        previous = p.read(p.STATIC/'protocol.json')
        self.assertEqual(len(p.cells(previous)),48)
        self.assertEqual(p.cells(previous)[:28],p.CELLS)
        self.assertEqual(sum((p.COUNTS | v.COUNTS)[s] for s,m in p.cells(previous)),113200)
        with self.assertRaises(ValueError):
            v.validate_gate(previous,dict(status='passed',binding='wrong'))
