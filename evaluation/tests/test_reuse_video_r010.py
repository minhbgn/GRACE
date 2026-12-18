"""Synthetic private journals and real Static 004 question IDs. No inference."""
from contextlib import ExitStack, nullcontext
import copy
import fcntl
import io
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from evaluation.protocols import postquant_images as p, postquant_videos as v
from evaluation.runners import reuse_video_r010 as reuse, run_postquant_images as runner
from evaluation.workers.postquant_images import append_record, records
from evaluation.workers.postquant_videos import Journal


class ReuseTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.previous = p.read(p.STATIC/'protocol.json')

    def setUp(self):
        stack = ExitStack()
        self.addCleanup(stack.close)
        self.exp = Path(stack.enter_context(tempfile.TemporaryDirectory()))
        stack.enter_context(patch.object(p,'EXP',self.exp))
        self.old = self.exp/'outputs'/reuse.OLD
        self.out = self.exp/'outputs'/reuse.NEW
        root = self.old/'full'
        root.mkdir(parents=True)
        (root/'.matrix.lock').touch()
        gate = self.old/'video_gate/report.json'
        runner.pin(gate,dict(status='passed'))
        stack.enter_context(patch.object(v,'validate_gate'))
        self.suite = v.REDRAW[0]
        self.method = 'baseline'
        base = dict(kind=p.FOLLOWUP_CONTRACT,retention=.1,video_only=True,
                    policy=dict(profile_samples=3,profile_warmup=1,profile_repeats=3,profile_tokens=32),
                    model_paths=dict(released_bf16='bf16',qat_w8='w8'),model_identity={'test':'hash'},
                    code={'kernel':'same'},video_code={})
        prompts = self.previous['video_prompt_hashes']
        old = self.protocol = dict(base, videos=self.previous['videos'],video_prompt_hashes=prompts,
            video_preflight={s:dict(status='passed',requests=len(h),prompt_identity=p.digest(h)) for s,h in prompts.items()},
            video_gate_sha256=p.audit.sha(gate))
        runner.pin(root/'protocol.json',old)
        self.target = dict(base, **v.screen(self.previous))
        stack.enter_context(patch.object(reuse,'OLD_MAPS',{k:p.digest(old[k]) for k in reuse.OLD_MAPS}))
        stack.enter_context(patch.object(runner,'prepare',return_value=(self.target,None)))
        self.binding = [p.digest(old), self.suite, self.method]
        self.meta = dict(adaptation=dict(requested_method='baseline',requested_retention=1.))
        self.controls = [dict(r,baseline_sampling_identity=v.sampling(self.meta)) for r in v.controls(self.suite)]
        stack.enter_context(patch.object(v,'controls',return_value=self.controls))
        self.origin = root/p.cell(self.suite,self.method,old)
        self.job = dict(protocol_identity=self.binding[0],model='released_bf16',model_path='bf16',
                        suite=self.suite,method=self.method,retention=1.,w8_runtime=None,policy=old['policy'],
                        video_manifest=old['videos'][self.suite],video_prompt_hashes=prompts[self.suite],
                        gpu='1',gpu_uuid_sha256=p.digest('1'))

    def generation(self,control,steps):
        n, text = control['original_input_visual_tokens'],control['input_text_tokens']
        size = n+text+steps-1
        return dict(output_text_tokens=steps,peak_gpu_allocated_bytes=7,fused_w8_calls=0,model_seconds=2.,
                    video_adaptation=dict(temporal_groups=control['groups'],requested_retention=1.),
                    original_input_visual_tokens=n,input_text_tokens=text,input_visual_tokens=n,
                    decoder_layer_visual_tokens=[n]*28,final_kv_tokens_by_layer=[size]*28,final_kv_tokens=size,
                    final_kv_bytes_by_layer=[size*4096]*28,final_kv_bytes=size*4096*28)

    def attempt(self,name,start,stop,torn=False):
        folder = self.origin/name
        runner.pin(folder/'job.json',self.job)
        with (folder/'private.jsonl').open('xb') as stream:
            for i in range(start,stop):
                control = self.controls[i]
                t = self.generation(control,2)
                t.update({k:x for k,x in control.items() if k != 'groups'})
                t.update(physical_gpu=1,gpu_uuid_sha256=p.digest('1'),max_new_tokens=256,fused_int4_calls=0,
                         fixed_output_profile_tokens=32,fixed_output_profile_seconds=[2.]*3 if i<3 else [],
                         fixed_output_profile_records=[self.generation(control,32)]*4 if i<3 else [],
                         sampling_identity=p.digest(self.meta),generated_token_ids=[5,6],request_seconds=3.)
                row = dict(raw=f'private-{i}',generation=dict(token_ids=[5,6]),sampling=self.meta)
                append_record(stream,self.binding,row,t)
            if torn:
                stream.write(b'incomplete last line')
        return folder/'private.jsonl'

    def snapshot(self):
        with patch('sys.stdout',new_callable=io.StringIO) as stdout:
            reuse.run(True)
        self.assertNotIn('private-',stdout.getvalue())
        receipt = reuse.verify_snapshot(self.out,self.target)
        frozen = dict(self.target,video_reuse=receipt)
        return reuse.imported_rows(self.out,frozen,self.suite,self.method)

    def new_job(self):
        return dict(self.job,protocol_identity='new',gpu='4',gpu_uuid_sha256=p.digest('4'),
                    video_manifest=self.target['videos'][self.suite],
                    video_prompt_hashes=self.target['video_prompt_hashes'][self.suite])

    def test_preview_multiple_attempts_reweight_profile_resume_and_tamper(self):
        path = self.attempt('attempt_001',0,6,True)
        original = path.read_bytes()
        self.attempt('attempt_002',6,10)
        with patch('sys.stdout',new_callable=io.StringIO) as stdout:
            reuse.run()
        self.assertIn('Reuse 4/5100',stdout.getvalue())
        self.assertFalse(self.out.exists())
        rows = self.snapshot()
        self.assertEqual(path.read_bytes(),original)
        self.assertEqual([t['source_index'] for r,t in rows],[3,7,8,10])
        self.assertEqual([t['index'] for r,t in rows],list(range(4)))
        self.assertEqual([t['expansion_weight'] for r,t in rows],
                         [x['expansion_weight'] for x in self.new_job()['video_manifest']['selected'][:4]])
        folder = self.out/'full'/'test'
        for start in (0,2):
            attempt = folder/f'attempt_{start}'
            attempt.mkdir(parents=True)
            with (attempt/'private.jsonl').open('xb') as stream:
                journal = Journal(attempt,self.new_job(),stream,rows)
                self.assertEqual(len(journal.saved),start)
                for i in range(start,start+2):
                    c = journal.controls[i]
                    profile = (self.meta,[2.]*3,[self.generation(c,32)]*4,9.) if i<3 else None
                    raw,trace = journal.reuse(i,profile=profile)
                    self.assertEqual(raw,'private-'+str(trace['reused_from_index']))
                    self.assertEqual(trace['physical_gpu'],1)
                    if profile:
                        self.assertEqual(trace['profile_physical_gpu'],4)
        self.assertEqual(len(list(records(folder,journal.binding))),4)
        with self.assertRaisesRegex(ValueError,'already has evidence'):
            reuse.run(True)
        imported = self.out/'reuse'/reuse.snapshot_file(self.suite,self.method)
        imported.write_bytes(b'corrupted')
        with self.assertRaisesRegex(ValueError,'hash mismatch'):
            reuse.verify_snapshot(self.out,self.target)

    def test_protocol_and_checkpoint_guards(self):
        for change in (dict(code={'kernel':'changed'}),dict(retention=.5),dict(model_identity={'test':'other'})):
            with self.assertRaises(ValueError):
                reuse.compatible(self.protocol,dict(self.target,**change),self.previous)
        changed = copy.deepcopy(self.target)
        changed['video_prompt_hashes'][self.suite][0] = 'different'
        with self.assertRaisesRegex(ValueError,'target selection'):
            reuse.compatible(self.protocol,changed,self.previous)
        path = self.attempt('attempt_001',0,5)
        path.write_bytes(path.read_bytes().replace(b'private-0',b'private-X'))
        with self.assertRaisesRegex(ValueError,'hash mismatch'), patch('sys.stdout',new_callable=io.StringIO):
            reuse.run(True)
        self.assertFalse((self.out/'reuse').exists())

    def test_live_source_and_prepared_destination_block_import(self):
        with (self.old/'full/.matrix.lock').open('rb') as file:
            fcntl.flock(file,fcntl.LOCK_EX)
            with self.assertRaises(BlockingIOError):
                reuse.run(True)
        (self.out/'preflight').mkdir(parents=True)
        with self.assertRaisesRegex(ValueError,'already has evidence'):
            reuse.run(True)

    def test_wrong_method_fails_before_copy(self):
        path = self.attempt('attempt_001',0,4)
        (path.parent/'job.json').write_text(json.dumps(dict(self.job,method='fastv')))
        with self.assertRaisesRegex(ValueError,'Foreign source'), patch('sys.stdout',new_callable=io.StringIO):
            reuse.run(True)
        self.assertFalse((self.out/'reuse').exists())

    def test_complete_cell_still_requires_full_hash_coverage(self):
        path = self.attempt('attempt_001',0,len(self.controls))
        original = p.read(p.STATIC/p.cell(self.suite,'baseline')/'completion.json')
        validated = {k:original[k] for k in ('population_estimates','metric','count','sample_identity','score_percent')}
        runner.pin(path.parent/'runtime.json',dict(runtime='BF16',converted_modules=0,fused_calls=0))
        runner.pin(path.parent/'validated.json',validated)
        runner.pin(path.parent/'exit.json',dict(returncode=0))
        for name in ('telemetry.jsonl','samples.jsonl','scoring_numeric.jsonl','dataset.json','results.json'):
            (path.parent/name).touch()
        runner.pin(self.origin/'COMPLETE.json',dict(validated,attempt='attempt_001',
                   sha256={f.name:p.audit.sha(f) for f in path.parent.iterdir()}))
        self.assertEqual(len(self.snapshot()),50)
        (path.parent/'samples.jsonl').write_text('changed')
        with self.assertRaisesRegex(ValueError,'hash mismatch'), patch('sys.stdout',new_callable=io.StringIO):
            reuse.collect(self.old,self.target)

    def test_worker_only_generates_missing_answer_and_diagnostics(self):
        import torch
        from evaluation.protocols import postquant_video_worker as w, video_memory_runtime as memory
        from evaluation.protocols import token_reduction_runtime as runtime, video_protocol
        self.attempt('attempt_001',0,10)
        imported = self.snapshot()
        attempt = self.out/'full/test/attempt_launch'
        job = self.new_job()
        job['video_prompt_hashes'] = [p.digest('prompt')]*50
        runner.pin(attempt/'job.json',job)
        docs = [dict(_grace_row=json.dumps(dict(id='fixture',asset='example')))]*50
        lmms = SimpleNamespace(video_no_network=nullcontext,video_task=lambda *args:None)
        class StopAfterBatch(Exception):
            pass
        def evaluate(model,**kwargs):
            model.task_dict = {'task':{'test':docs}}
            results = model.generate_until([SimpleNamespace(args=('prompt',{},None,i,'task','test')) for i in range(5)])
            self.assertEqual(results,[row['raw'] for row,t in imported]+['new'])
            raise StopAfterBatch
        modules = {'lmms_eval':SimpleNamespace(evaluator=SimpleNamespace(simple_evaluate=evaluate)),
                   'lmms_eval.api.model':SimpleNamespace(lmms=object),
                   'lmms_eval.tasks':SimpleNamespace(TaskManager=Mock()),
                   'lmms_eval.utils':SimpleNamespace(handle_non_serializable=str)}
        processor = Mock()
        processor.tokenizer.eos_token_id = 8
        processor.tokenizer.decode.return_value = 'new'
        calls = []
        def measure(model,inputs,method,cap,**opts):
            calls.append((journal.index,cap,opts.get('fixed',False)))
            return torch.tensor([[5,6]]),self.generation(journal.controls[journal.index],cap if cap==32 else 2)
        with ExitStack() as stack:
            # Restore only the harness stubs. Keep lazy imports used by later workers.
            for name, module in modules.items():
                if name in sys.modules:
                    stack.callback(sys.modules.__setitem__, name, sys.modules[name])
                else:
                    stack.callback(sys.modules.pop, name, None)
                sys.modules[name] = module
            for obj,field,result in [(w,'configure_tasks',lmms),(w,'streamed_vision',nullcontext()),
                    (w,'resolved_rows',(docs,{})),(w,'rendered_rows',([dict(prompt='prompt')]*50,docs)),
                    (runtime,'load_model',(Mock(),dict(fused_calls=0))),
                    (memory,'adaptive_video_inputs',(Mock(),self.meta)),
                    (torch.cuda,'get_device_properties',SimpleNamespace(total_memory=40000000000)),
                    (torch.cuda,'reset_peak_memory_stats',None),(torch.cuda,'max_memory_allocated',7),
                    (torch.cuda,'max_memory_reserved',9)]:
                stack.enter_context(patch.object(obj,field,return_value=result))
            stack.enter_context(patch.object(video_protocol,'local_video',nullcontext))
            stack.enter_context(patch('transformers.AutoProcessor.from_pretrained',return_value=processor))
            stack.callback(torch.set_grad_enabled,torch.is_grad_enabled())
            stream = stack.enter_context((attempt/'private.jsonl').open('xb'))
            journal = Journal(attempt,job,stream,imported)
            with self.assertRaises(StopAfterBatch):
                w.video_worker(attempt/'job.json',Mock(),measure=measure,journal=journal)
            self.assertEqual(calls,[(i,32,True) for i in range(3) for _ in range(4)]+[(4,256,False)])
            self.assertEqual(len(list(records(attempt.parent,journal.binding))),5)
