"""CPU-only full-image scheduling, interruption and audited worker integration."""
import base64
from contextlib import ExitStack
import gzip
import io
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import time
from types import SimpleNamespace
import unittest
from unittest.mock import patch, Mock

from evaluation.audits import export_postquant_images as exporter
from evaluation.protocols import postquant_images as p
from evaluation.runners import run_postquant_images as runner
from evaluation.workers import postquant_images as worker


class PreparationTests(unittest.TestCase):
    def test_joint_check_then_gate_required_for_run_and_resume(self):
        from evaluation.protocols import feature_reduction_contract, postquant_static, qat_w8_runtime
        from evaluation.runners import run_lmms_matrix as lmms, run_token_reduction_matrix as matrix

        with TemporaryDirectory() as tmp, ExitStack() as stack:
            exp = Path(tmp)
            original = exp / 'smoke'
            w8 = dict(model_identity={'weights': 'test'}, environment={'triton': 'test'})
            runner.pin(original / 'w8/report.json', w8)
            runner.pin(original / 'features/report.json', {})
            policy = dict(w8_gate_sha256=runner.sha(original / 'w8/report.json'),
                          feature_reduction_gate_sha256=runner.sha(original / 'features/report.json'),
                          feature_reduction={})
            images = dict(suites=dict(mmstar=dict(count=1)))
            smoke = dict(policy=policy, environment={})
            previous = dict(policy=dict(image_pilot=images))
            model = SimpleNamespace(paths={'qat_w8': exp / 'model'}, spec={},
                                    provenance=lambda _: {}, validate_export=lambda _: {})
            stack.enter_context(patch.object(p, 'EXP', exp))
            stack.enter_context(patch.object(p, 'COUNTS', {'mmstar': 1}))
            stack.enter_context(patch.object(p, 'review', return_value=(smoke, previous, {})))
            stack.enter_context(patch.object(matrix, 'source_check'))
            stack.enter_context(patch.object(lmms, 'environment', return_value={}))
            stack.enter_context(patch.object(matrix, 'Experiment', return_value=model))
            stack.enter_context(patch.object(matrix, 'dataset_fingerprint',
                return_value=p.read(p.STATIC / 'datasets/image_assets.json')))
            stack.enter_context(patch.object(postquant_static, 'full_image_manifests', return_value=images))
            stack.enter_context(patch.object(qat_w8_runtime, 'validate_w8_gate'))
            stack.enter_context(patch.object(feature_reduction_contract, 'validate_gate'))
            stack.enter_context(patch.object(runner.v, 'prepare',
                side_effect=lambda f, _: f.update(kind=runner.v.CONTRACT, videos={'tempcompass': {}})))
            validate = stack.enter_context(patch.object(runner.v, 'validate_gate'))
            stack.enter_context(patch.dict('os.environ', {}))
            stack.enter_context(patch.object(p, 'pending', return_value=[]))
            launch = stack.enter_context(patch.object(runner, 'run'))

            def invoke(action, *options):
                argv = ['runner', action, '--with-video', '--original', str(original), *options]
                with patch.object(sys, 'argv', argv):
                    runner.main()

            root = exp / 'outputs/postquant_joint_001'
            invoke('check')
            preflight = p.read(root / 'preflight/protocol.json')
            self.assertEqual(preflight['model_identity'], w8['model_identity'])
            self.assertNotIn('video_gate_sha256', preflight)
            validate.assert_not_called()
            with self.assertRaisesRegex(ValueError, 'Run the joint video gate'):
                invoke('run', '--gpus', '0', '--budget-hours', '1')
            self.assertFalse((root / 'full/protocol.json').exists())

            report = dict(status='passed', binding=runner.v.binding(preflight))
            gate = root / 'video_gate/report.json'
            runner.pin(gate, report)
            invoke('run', '--gpus', '0,1,2,4', '--budget-hours', '1')
            invoke('run', '--gpus', '1,4', '--budget-hours', '1')
            full = p.read(root / 'full/protocol.json')
            self.assertEqual(full, dict(preflight, video_gate_sha256=runner.sha(gate)))
            self.assertEqual(validate.call_count, 2)
            self.assertTrue(all(c.args[1] == report for c in validate.call_args_list))
            launch.assert_not_called()
            image_only, _ = runner.prepare(exp / 'image_only', original)
            self.assertNotIn('video_gate_sha256', image_only)
            self.assertEqual(image_only['model_identity'], w8['model_identity'])


class QueueTests(unittest.TestCase):
    def test_real_subprocess_stop_four_resume_two_skip_verified_then_expand(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            started, completed, children = [], set(), []
            frozen = dict(videos={'tempcompass':{},'videomme':{}})
            tasks_in_order = p.cells(frozen)
            devices = dict.fromkeys(['0','1','2','4'])
            def launch(root, frozen, model, task, gpu, device, lock):
                attempt = root / p.cell(*task) / f'attempt_{len(started)}'
                attempt.mkdir(parents=True)
                started.append((task,gpu))
                delay = 60 if len(started) in (2,3,4,5) else 0
                child = subprocess.Popen([sys.executable, '-c', f'import time;time.sleep({delay})'],
                                         start_new_session=True)
                children.append(child)
                return child, attempt, task

            def finish(root, frozen, item):
                process, attempt, task = item
                self.assertEqual(process.returncode, 0)
                self.assertNotIn(task, completed)
                completed.add(task)

            def dispatch(devices, stop):
                tasks = p.pending(root, frozen)
                runner.dispatch(root, frozen, None, tasks, devices, None,
                                time.monotonic()+15, stop, Mock(), Mock())

            with patch.object(runner, 'launch', launch), patch.object(runner, 'finish', finish), \
                 patch.object(p, 'completion', lambda r, f, s, m: {} if (s,m) in completed else None):
                with self.assertRaises(InterruptedError):
                    dispatch(devices, lambda:len(started) >= 5)
                self.assertTrue(all(c.poll() is not None for c in children))
                self.assertEqual([d for _,d in started[:4]], list(devices))
                self.assertEqual(completed, {tasks_in_order[0]})
                self.assertEqual(p.pending(root, frozen), tasks_in_order[1:])
                dispatch({'1':None,'4':None}, lambda:False)
                self.assertEqual([task for task,_ in started[5:]], tasks_in_order[1:])
                self.assertEqual({gpu for _,gpu in started[5:]}, {'1','4'})
                dispatch(devices, lambda:False)
                self.assertEqual(len(started), 5+len(tasks_in_order)-1)
                self.assertEqual(completed, set(tasks_in_order))

    def test_nonzero_worker_stops_queue_and_requires_explicit_review(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            def failed(*args):
                attempt = root / p.cell(*args[3]) / 'attempt_01'
                attempt.mkdir(parents=True)
                return Mock(poll=lambda:1, returncode=1), attempt, args[3]
            with patch.object(runner,'launch',side_effect=failed) as launch:
                with self.assertRaisesRegex(RuntimeError, 'Worker failed'):
                    runner.dispatch(root, {}, None, p.CELLS, {'0':None}, None, time.monotonic()+10,
                                    lambda:False, Mock(), Mock())
                self.assertEqual(launch.call_count, 1)
            with self.assertRaisesRegex(ValueError, 'retry-failed'):
                p.pending(root,{})
            self.assertEqual(p.pending(root,{},True), p.CELLS)

    def test_expired_budget_starts_nothing(self):
        with patch.object(runner,'launch') as launch, self.assertRaises(InterruptedError):
            runner.dispatch(None, {}, None, p.CELLS, {'0':None}, None, 0, lambda:False, Mock(), Mock())
        launch.assert_not_called()

    def test_checkpoint_torn_tail_wrong_binding_corruption(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            attempt = root / 'attempt_1'
            attempt.mkdir()
            path = attempt / 'private.jsonl'
            with path.open('wb') as stream:
                worker.append_record(stream, ['bound'], {'generation':{'token_ids':[11]}},
                                     {'index':0,'generated_token_ids':[11]})
                stream.write(b'unfinished')
            self.assertEqual(len(list(worker.records(root,['bound']))), 1)
            with self.assertRaises(ValueError):
                list(worker.records(root,['other']))
            path.write_bytes(path.read_bytes().replace(b'11]', b'12]'))
            with self.assertRaisesRegex(ValueError, 'hash'):
                list(worker.records(root,['bound']))

    def test_smoke_traces_and_method_specific_budgets(self):
        for method in p.METHODS:
            rows = (p.SMOKE / p.cell('mmstar',method) / 'telemetry-000.jsonl').read_text().splitlines()
            for i,line in enumerate(rows):
                t = json.loads(line)
                p.validate_trace(method,t,i)
                t['decoder_layer_visual_tokens'][-1] += 1
                with self.assertRaises(ValueError):
                    p.validate_trace(method,t,i)


class WorkerTests(unittest.TestCase):
    def test_mmstar_native_loop_interrupt_resume_scoring_completion_export(self):
        # Real script, progress, scorer and files. Replace CUDA, model and private assets only.
        import torch
        from PIL import Image
        from evaluation.protocols import qat_w8_runtime
        from evaluation.protocols.feature_reduction_runtime import FeatureMeasuredGenerator
        from evaluation.runners import run_token_reduction_matrix as matrix
        with TemporaryDirectory() as tmp, ExitStack() as stack:
            repo = Path(tmp)
            root = repo / 'outputs/images/full'
            (repo/'reports/run_audits').mkdir(parents=True)
            suite, method = 'mmstar', 'sparsevlm'
            folder = p.cell(suite,method)
            traces = [json.loads(line) for line in (p.SMOKE / folder / 'telemetry-000.jsonl').read_text().splitlines()]
            buf = io.BytesIO()
            Image.new('RGB',(2,2)).save(buf,format='PNG')
            encoded = base64.b64encode(buf.getvalue()).decode()
            tsv = repo / 'synthetic.tsv'
            tsv.write_text('index\timage\tquestion\tanswer\n'+''.join(
                f'{i}\t{encoded}\tSynthetic\tA\n' for i in range(3)))
            source = [((i,), 'A') for i in range(3)]
            population = dict(count=3, indices=[0,1,2], sample_identity=p.digest(source),
                              source_identity=p.digest(source))
            policy = dict(p.read(p.SMOKE/'protocol.json')['policy'],image_pilot=dict(suites={suite:population}))
            # Synthetic report bytes exercise exact SHA binding in the exporter.
            for name, report, key in [('w8','gate.json','w8_gate_sha256'),
                                      ('features','feature_reduction_gate.json','feature_reduction_gate_sha256')]:
                target = repo/name/'report.json'
                runner.pin(target, p.read(p.SMOKE/report))
                policy[key] = p.audit.sha(target)
            identity = p.read(p.SMOKE/'gate.json')['model_identity']
            frozen = dict(kind=p.CONTRACT, policy=policy, code={}, model_identity=identity,
                          controls_manifest_sha256=p.RECEIPTS[p.STATIC])
            runner.pin(root/'protocol.json',frozen)
            for name in ['datasets/mmstar.json','datasets/image_assets.json','qat_w8/model_provenance.json']:
                runner.pin(root/name,{})
            class Processor:
                tokenizer = SimpleNamespace(bos_token_id=1, eos_token_id=2, pad_token_id=2, decode=lambda *a,**k:'A')
                image_processor = SimpleNamespace()
                def apply_chat_template(self,*a,**kw):
                    return 'synthetic'
                def __call__(self,*a,**kw):
                    return SimpleNamespace(to=lambda device: {'input_ids':torch.tensor([[1,3]])})
            class Model:
                config = SimpleNamespace(text_config=SimpleNamespace(num_hidden_layers=28))
                def to(self,*a):
                    return self
                def eval(self):
                    return self
            def load(*a,**kw):
                audit = p.read(p.SMOKE/folder/'runtime.json')
                audit['fused_calls'] = 0
                return Model(),audit
            generated = []
            def once(self,inputs,cap,fixed=False):
                if fixed:
                    return None, dict(model_seconds=1.)
                if self.index == 1 and self.job['gpu'] == '2':
                    raise KeyboardInterrupt
                generated.append(self.index)
                self.audit['fused_calls'] += 398
                return torch.tensor([[7,2]]), dict(traces[self.index])
            stack.enter_context(patch.dict('os.environ',MMSTAR_TSV=str(tsv)))
            stack.enter_context(patch.object(sys,'argv',[]))
            stack.enter_context(patch.object(p,'sources',return_value={}))
            stack.enter_context(patch.object(p,'controls',lambda s:iter(
                (i,r['original_input_visual_tokens'],r['input_text_tokens']) for i,r in enumerate(traces))))
            stack.enter_context(patch.object(matrix,'source_check'))
            stack.enter_context(patch.object(matrix,'source_samples',return_value=source))
            stack.enter_context(patch.dict(matrix.EXPECTED,mmstar=3))
            stack.enter_context(patch.object(matrix,'metadata',return_value={}))
            stack.enter_context(patch.object(qat_w8_runtime,'load_w8',load))
            stack.enter_context(patch.object(FeatureMeasuredGenerator,'once',once))
            stack.enter_context(patch('transformers.AutoProcessor.from_pretrained',return_value=Processor()))
            for name in ('set_device','reset_peak_memory_stats','max_memory_allocated'):
                stack.enter_context(patch.object(torch.cuda,name,return_value=100))
            stack.enter_context(torch.no_grad())
            def run(i,gpu):
                attempt = root / folder / ('attempt_'+str(i))
                job = dict(suite=suite,method=method,policy=policy,protocol_identity=p.digest(frozen),
                           model='qat_w8',model_path='synthetic',gpu=gpu,limit=None,retention=.5,
                           gpu_uuid_sha256=p.digest(gpu), w8_runtime='packed',reserve_gpus=False)
                runner.pin(attempt/'job.json',job)
                worker.worker(attempt/'job.json')
                runner.finish(root,frozen,(SimpleNamespace(returncode=0),attempt,(suite,method)))
            with self.assertRaises(KeyboardInterrupt):
                run(1,'2')
            run(2,'4')
            done = p.completion(root,frozen,suite,method)
            self.assertEqual((done['count'],done['restored_rows'],done['score_percent']), (3,1,100.))
            self.assertEqual(generated,[0,1,2])
            stack.enter_context(patch.object(p,'ROOT',repo))
            stack.enter_context(patch.object(p,'CELLS',[(suite,method)]))
            stack.enter_context(patch.object(p,'COUNTS',{suite:3}))
            stack.enter_context(patch.object(p,'review'))
            stack.enter_context(patch.object(p,'STATIC',repo/'controls'))
            for ref in ('baseline','fastv'):
                runner.pin(p.STATIC/p.cell(suite,ref)/'completion.json',done)
            bundle = exporter.export(root,repo)
            p.audit.verify(bundle)
            with gzip.open(bundle/folder/'telemetry-000.jsonl.gz','rt') as stream:
                rows = list(map(json.loads,stream))
            self.assertEqual([r['physical_gpu'] for r in rows],[2,4,4])
            self.assertTrue(all('generated_token_ids' not in r for r in rows))
            self.assertFalse(list(bundle.rglob('private.jsonl')))
            (root/folder/'attempt_2'/'results.json').write_text('corruption')
            with self.assertRaisesRegex(ValueError,'hash mismatch'):
                p.pending(root,frozen)
