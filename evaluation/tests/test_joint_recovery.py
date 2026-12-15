"""Joint 003 regression tests with synthetic local records, no model assets."""
from contextlib import ExitStack
import gzip
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import torch

from evaluation.audits import export_postquant_images as exporter, joint_sensitivity as stats
from evaluation.protocols import joint_recovery as recovery, postquant_images as p, postquant_videos as v
from evaluation.protocols import video_reducers as reducers
from evaluation.runners.run_postquant_images import pin
from evaluation.workers.postquant_images import records
from evaluation.workers.postquant_videos import Journal


class PriorityTests(unittest.TestCase):
    def test_original_boundary_and_gpu_headroom(self):
        self.assertIsNone(reducers.priority_buffer(512,131072,torch.device('cpu'),None))
        value = reducers.priority_buffer(525,127872,torch.device('cpu'),None)
        self.assertEqual((value.shape,value.dtype), ((525,127872),torch.float32))
        self.assertGreater(value.numel()*4, 256 * 1024**2)
        from types import SimpleNamespace
        with patch.object(torch.cuda,'get_device_properties',return_value=SimpleNamespace(total_memory=40*1024**3)), \
                patch.object(torch.cuda,'memory_allocated',return_value=35*1024**3):
            with self.assertRaisesRegex(RuntimeError, 'raters=525 visual=127872'):
                reducers.priority_buffer(525,127872,torch.device('cuda'),None)

    @torch.inference_mode()
    def test_exact_fp32_table_across_full_and_ragged_groups(self):
        from evaluation.tests.test_fastv import tiny_model
        torch.manual_seed(4)
        decoder = tiny_model().eval().bfloat16().model.language_model
        layer = decoder.layers[1]
        n = 127
        mask = torch.arange(n) % 4 != 0
        mask[-19:] = False
        raters = torch.arange(n-19,n)
        args = (layer,decoder,torch.randn(1,n,32).bfloat16(),torch.arange(n).expand(3,1,n),
                raters,torch.randn(1,decoder.config.num_key_value_heads,n,layer.self_attn.head_dim).bfloat16(),mask)
        dense = reducers.global_attention(*args)
        with patch.object(reducers, 'CAT_LIMIT_BYTES', 0):
            direct = reducers.global_attention(*args)
        self.assertEqual(direct.shape,(19,int(mask.sum())))
        self.assertTrue(torch.equal(dense,direct))
        self.assertTrue(direct.is_contiguous())


    @torch.inference_mode()
    def test_above_legacy_limit_end_to_end_priority_and_rank(self):
        from evaluation.tests.test_fastv import tiny_model
        from evaluation.protocols.feature_selectors import ReductionConfig
        torch.manual_seed(42)
        decoder = tiny_model().eval().bfloat16().model.language_model
        layer = decoder.layers[1]
        visual = 127872
        n = visual + 525
        mask = torch.arange(n) < visual
        hidden = torch.randn(1,n,32).bfloat16()
        positions = torch.arange(n).expand(3,1,n)
        keys = torch.randn(1,decoder.config.num_key_value_heads,n,layer.self_attn.head_dim).bfloat16()
        def attention(ids):
            return reducers.global_attention(layer,decoder,hidden,positions,ids,keys,mask)
        raters = torch.arange(visual,n)
        large = attention(raters)
        self.assertEqual(large.numel()*4,268531200)
        for start in (0,512,520):
            self.assertTrue(torch.equal(large[start:start+8],attention(raters[start:start+8])))
        kept, groups, evidence = reducers.sparse_selection(large,hidden[0,:visual],
                                                           ReductionConfig('sparsevlm_fixed',.5))
        self.assertEqual((len(kept),groups,evidence['priority_rank']),(63936,[],525))

    def test_both_sparse_gates_match_dense_reference(self):
        from evaluation.tests.check_video_reducers import adapter_checks, check_priority_storage
        from evaluation.tests.test_fastv import tiny_model
        from evaluation.tests.test_video_fastv import features
        from transformers import Qwen3VLForConditionalGeneration
        torch.manual_seed(6)
        cfg = tiny_model().config
        cfg.text_config.num_hidden_layers = 28
        model = Qwen3VLForConditionalGeneration(cfg).eval().bfloat16()
        policy = p.read(p.EXP/'feature_reduction.json')
        h,pos,m,d = features(83)
        f = h.bfloat16(),pos,m,[x.bfloat16() for x in d]
        for method in ('sparsevlm_fixed','sparsevlm'):
            _, trace = adapter_checks(model, f, policy, method, 7, chunk=10)
            self.assertTrue(check_priority_storage(model, f, policy, method, 7, trace, chunk=10))
            trace['selection_events'][0]['priority_bytes'] += 4
            with self.assertRaisesRegex(ValueError, 'priority storage'):
                v.validate_generation(method, trace, int(m.sum()), 83-int(m.sum()), 3, 7, kv_bytes=64, chunk=10)


class RecoveryTests(unittest.TestCase):
    def test_reject_unreviewed_source_and_protocol_changes(self):
        old = dict(kind=v.CONTRACT,code={'unchanged':'abc'},video_code={},policy={'seed':42})
        maps = {k:p.digest(old[k]) for k in recovery.SOURCE_MAPS}
        new = dict(old,code=old['code'] | dict.fromkeys(recovery.ADDED,'new'))
        with patch.object(recovery,'SOURCE_MAPS',maps):
            recovery.compatible(old,new)
            for invalid in [dict(new,policy={'seed':43}),dict(new,code=dict(new['code'],unchanged='other'))]:
                with self.assertRaises(ValueError):
                    recovery.compatible(old,invalid)
            with self.assertRaises(ValueError):
                recovery.compatible(dict(old,video_code={'extra':1}),new)

    def test_completed_cell_prefix_interruption_and_mixed_export(self):
        with TemporaryDirectory() as tmp, ExitStack() as stack:
            base = Path(tmp)
            (base/'reports/run_audits').mkdir(parents=True)
            old_root, root = [base/f'postquant_joint_00{i}/full' for i in (2,3)]
            suite, methods = 'tempcompass', ('dart','sparsevlm_fixed')
            rows = [dict(index=i,question_identity=p.digest(i),video_identity=p.digest(i),expansion_weight=1)
                    for i in range(4)]
            manifest = dict(selected=rows,population_count=4,subset_identity=p.digest(rows))
            policy = {}
            for name, report, key in [('w8','gate.json','w8_gate_sha256'),
                                      ('features','feature_reduction_gate.json','feature_reduction_gate_sha256')]:
                pin(base/name/'report.json',p.read(p.SMOKE/report))
                policy[key] = p.audit.sha(base/name/'report.json')
            old = dict(kind=v.CONTRACT,policy=policy,code={},video_code={},model_identity={'qat_quantized_weights.bin':'weights'},
                       videos={suite:manifest},video_prompt_hashes={suite:[p.digest(i) for i in range(4)]},
                       controls_manifest_sha256=p.RECEIPTS[p.STATIC])
            new = dict(old,code=dict.fromkeys(recovery.ADDED,'new'))
            for folder, f in [(old_root,old),(root,new)]:
                gate = folder.parent/'video_gate/report.json'
                pin(gate,dict(status='passed',binding=p.digest(folder.parent.name)))
                f['video_gate_sha256'] = p.audit.sha(gate)
            pin(old_root/'protocol.json',old)
            pin(root/'qat_w8/model_provenance.json',{})
            pin(root/'datasets/image_assets.json',{})
            controls = []
            for i in range(4):
                controls.append(dict(index=i,source_index=i,question_identity=p.digest(i),expansion_weight=1,
                                     baseline_sampling_identity=v.sampling(dict(adaptation={}))))
            for obj, field, value in [(p,'ROOT',base),(p,'STATIC',base/'static'),(p,'CELLS',[]),(p,'COUNTS',{}),
                    (p,'METHODS',methods),(v,'COUNTS',{suite:4}),
                    (recovery,'SOURCE_MAPS',{k:p.digest(old[k]) for k in recovery.SOURCE_MAPS})]:
                stack.enter_context(patch.object(obj,field,value))
            for obj, field in [(p,'review'),(v,'validate_gate'),(v,'validate_trace')]:
                stack.enter_context(patch.object(obj,field))
            stack.enter_context(patch.object(v,'controls',return_value=controls))
            # Use actual source files in the exporter's current-checkout audit.
            for name in recovery.ADDED:
                pin(base/name,{})
            validation = dict(count=4,metric='score',score_percent=100,output_cutoffs=0,sample_identity=p.digest(rows),
                population_estimates=dict(weighted_estimated_accuracy_percent=100,subset_identity=manifest['subset_identity']),
                telemetry=dict(model_seconds=dict(total=4)))
            for ref in stats.REFERENCES:
                control = p.STATIC/p.cell(suite,ref)
                pin(control/'completion.json',validation)
                with gzip.open(control/'telemetry-000.jsonl.gz','wt') as stream:
                    for t in controls:
                        stream.write(json.dumps(dict(t,correct=1,model_seconds=2))+'\n')

            def attempt(folder, f, method, name, start, stop, finish=False):
                target = folder/p.cell(suite,method)/name
                job = dict(suite=suite,method=method,model='qat_w8',retention=.5,w8_runtime='packed',policy=policy,
                           protocol_identity=p.digest(f),gpu='1',gpu_uuid_sha256=p.digest('1'),
                           video_prompt_hashes=f['video_prompt_hashes'][suite],video_manifest=manifest)
                if source := p.prior(f,suite,method):
                    job['prior'] = source
                pin(target/'job.json',job)
                with (target/'private.jsonl').open('xb') as stream:
                    journal = Journal(target,job,stream)
                    self.assertEqual(len(journal.saved),start)
                    for i in range(start,stop):
                        meta = dict(adaptation={})
                        trace = dict(controls[i],generated_token_ids=[1],output_text_tokens=1,
                                     model_seconds=1,sampling_identity=p.digest(meta))
                        if i == 1 and method == methods[1]:
                            trace['selection_events'] = [dict(priority_bytes=300*1024**2)]
                        journal.persist('private reply',trace,meta)
                    if not finish:
                        stream.write(b'torn')
                if finish:
                    data = [t for _,t in records(target.parent,journal.binding,job.get('prior'))]
                    self.assertEqual([t['index'] for t in data],list(range(4)))
                    for key, value in [('telemetry',data),('scoring_numeric',[dict(t,correct=1) for t in data])]:
                        (target/(key+'.jsonl')).write_text(''.join(json.dumps(t)+'\n' for t in value))
                    pin(target/'runtime.json',dict(converted_modules=196,exact_export_reconstruction=True,sidecar_sha256='weights'))
                    pin(target/'exit.json',dict(returncode=0))
                    pin(target/'validated.json',validation)
                    for key in ('dataset.json','results.json','samples.jsonl'):
                        pin(target/key,{})
                    pin(target.parent/'COMPLETE.json',dict(validation,attempt=name,
                        sha256={path.name:p.audit.sha(path) for path in target.iterdir()}))
                return target
            attempt(old_root,old,methods[0],'attempt_1',0,4,True)
            failed = attempt(old_root,old,methods[1],'attempt_2',0,1)
            pin(failed/'status.json',dict(stage='worker_failed',message=recovery.MATRIX_ERROR,
                                          completed=1,method=methods[1],suite=suite))
            (failed/'events.jsonl').write_text(json.dumps(dict(stage='generation_start',index=1))+'\n')
            before = {path:p.audit.sha(path) for path in old_root.rglob('*') if path.is_file()}
            recovery.prepare(root,new)
            self.assertEqual(len(new['recovery']['failed_questions']),1)
            pin(root/'protocol.json',new)
            self.assertEqual(p.pending(root,new),[(suite,methods[1])])
            attempt(root,new,methods[1],'attempt_3',1,2)
            attempt(root,new,methods[1],'attempt_4',2,4,True)
            self.assertEqual(p.pending(root,new),[])
            bundle = exporter.export(root,base)
            p.audit.verify(bundle)
            self.assertEqual([r['joint_002_questions'] for r in p.read(bundle/'comparison.json')['rows']],[4,1])
            result = p.read(bundle/'sensitivity.json')
            self.assertEqual([r['index'] for r in result['flagged_questions']],[1])
            self.assertTrue(result['flagged_questions'][0]['methods'][methods[1]]['oversize'])
            group = result['groups']['pooled_video']['matrix_failure_002']['comparisons'][0]
            self.assertEqual(group['all']['speedup'],2)
            self.assertNotIn('exploratory_clip_jackknife_95',group)
            self.assertFalse(list(bundle.rglob('private.jsonl')))
            self.assertTrue(all(p.audit.sha(path)==h for path,h in before.items()))
            (failed/'private.jsonl').write_bytes(b'changed')
            with self.assertRaisesRegex(ValueError,'journals changed'):
                list(records(root/p.cell(suite,methods[1]),[p.digest(new),suite,methods[1]],
                             p.prior(new,suite,methods[1])))

    def test_paired_effect_and_clip_unit(self):
        rows = [dict(failed=i<2,video_identity=i,weight=1,methods=dict(
            arm=dict(correct=int(i>=2),model_seconds=3 if i<2 else 1),
            ref=dict(correct=1,model_seconds=2))) for i in range(4)]
        report = stats.contrast(rows,'failed','arm','ref',False)
        self.assertEqual(report['inclusion_effect']['accuracy_delta_pp'],-50)
        self.assertEqual(report['inclusion_effect']['time_saved_pp'],-50)
        self.assertIn('exploratory_clip_jackknife_95',report)
        rows[0]['video_identity'] = 1
        self.assertNotIn('exploratory_clip_jackknife_95',stats.contrast(rows,'failed','arm','ref',True))
