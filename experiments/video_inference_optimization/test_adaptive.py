"""Offline controller, receipt replay, and tiny-model checks. No asset-machine access."""
from argparse import Namespace
from contextlib import redirect_stdout, nullcontext
from dataclasses import replace
from io import StringIO
import itertools
import os
from pathlib import Path
import tempfile
import time
import unittest
from unittest.mock import patch

from evaluation.protocols import postquant_images as p, video_trial as t
from evaluation.protocols.video_trial_profile import summarize
from . import adaptive as a, adaptive_audit as audit, adaptive_worker as worker, run_adaptive as launch
from .test_parallel import fake_gpu


class Policy(unittest.TestCase):
    def test_all_paths(self):
        for b, c, d in itertools.product((False, True), (1, 2, 4), (False, True)):
            with self.subTest(b=b, c=c, d=d):
                def dispatch(job):
                    stage, names = job['stage'], job['configs']
                    rates = {name: [100., 100.] for name in names}
                    if stage == 'B':
                        rates['B'] = [105., 105.] if b else [99., 99.]
                    elif stage == 'C':
                        self.assertEqual(names[0], 'B' if b else 'A')
                        if c != 1:
                            rates[names[1 if c == 2 else 2]] = [108., 108.]
                    elif stage == 'D':
                        serial = replace(a.A, features_device=b, threads=c)
                        self.assertEqual(names[-2:], [a.label(serial), a.label(replace(serial, ahead=True))])
                        rates[names[-2]] = [105., 105.] if serial != a.A else [100., 100.]
                        rates[names[-1]] = [115., 115.] if d else [99., 99.]
                    elif stage == 'confirm' and len(names) > 1:
                        rates[names[-1]] = [110., 110.]
                    return a.BY_NAME[a.choose(job, rates)['carry']]

                result = a.schedule(dispatch)
                self.assertEqual(set(result.values()), {a.label(replace(a.A, features_device=b, threads=c, ahead=d))})

    def test_threshold_and_four_vs_two(self):
        job = dict(stage='C', configs=['A', 'C2', 'C4'])
        for two, four, expected in [([102., 102.], [103., 103.], 'C2'),
                                   ([101.9, 104.], [101., 99.], 'A'),
                                   ([103., 103.], [108., 108.], 'C4'),
                                   ([103., 103.], [106., 104.], 'C2')]:
            self.assertEqual(a.choose(job, dict(A=[100., 100.], C2=two, C4=four))['carry'], expected)

    def test_split_config_and_reject_other_switches(self):
        self.assertEqual(len(a.BY_NAME), 12)
        for name, config in a.BY_NAME.items():
            cpu, gpu, ahead = a.split(config)
            self.assertEqual(replace(cpu, ahead=ahead, features_device=gpu.features_device), config)
        for invalid in (dict(groups=2), dict(chunk=1024), dict(threads=3), dict(append_kv=True)):
            with self.assertRaises(ValueError):
                a.split(replace(a.A, **invalid))

    def test_direct_comparison_and_queue_weighting(self):
        job = a.task('fastv', 'D', [a.A, a.BY_NAME['B'], a.BY_NAME['B+D']], a.QUEUES)
        speeds = {'A': [100]*2, 'B': [95]*2, 'B+D': [101]*2}
        self.assertEqual(a.choose(job, speeds)['carry'], 'A')
        group = [dict(config=n, seconds=s) for n in job['configs'] for s in (1, 9)]
        self.assertEqual(a.rates(job, [group, group])['A'], [3240]*2)


def metric(method, k, fixed):
    case = a.controls()[k]
    n = case['original_input_visual_tokens']
    layers, events = [n]*28, []
    for i in {'dart': [1], 'sparsevlm': [1, 5, 14], 'fastv': [1]}.get(method, []):
        keep = max(1, round(n*.1))
        if method != 'fastv':
            events.append(dict(layer=i, before=n, after=keep, clusters=0, recycled=0))
        n = keep
        layers[i+1:] = [n]*(27-i)
    row = dict.fromkeys(audit.TIMES, .01)
    row.update(input_visual_tokens=n, output_text_tokens=2, peak_allocated=123, peak_reserved=456,
               final_kv_bytes=4096*(sum(layers)+28*(case['input_text_tokens']+1)), events=events,
               packed_calls=0 if method == 'baseline' else 196, identity=p.digest([method, k, fixed]))
    if method in t.METHODS and k in [a.key(*pair) for pair in t.FIXTURES]:
        i = [a.key(*pair) for pair in t.FIXTURES].index(k)
        prior = a.reference()[method]
        ref = prior['checks'][i]['reference'] if fixed else prior['rounds'][0]['reference']['rows'][i]
        row['identity'] = ref['identity']
    if not fixed:
        row.update(case=k, request_seconds=.3, wait_seconds=.1, transfer_seconds=.01,
                   cpu_seconds=.1, ttft_seconds=.12, host_peak_rss=789)
    return row


class Synthetic(worker.Trial):
    """Use the real scheduling and input witness paths with simulated measurements."""
    def build(self, name, k, stop, witness=False):
        return None, None, dict(total=.2), dict(pixels=p.digest(k))

    def fixed(self, k, names, profile):
        check = dict(case=k, rows=[dict(metric(self.method, k, True), config=n) for n in names])
        if len(names) == 2:
            check['scaled_logit_error'] = [0., 0.]
            check['max_abs'] = dict(features=[0]*4, positions=0, mask=0, logits=[0]*2)
        if profile:
            op = summarize(dict(cpu=[dict(calls=196, cpu_us=1., device_us=1., annotation=True, legacy=False)],
                                cuda=[]))
            check['kernels'] = dict(operators=dict.fromkeys(('trial.DynamicLayer.update',
                'trial.QATW8Linear.forward', 'trial.chunk_attention_mask', 'aten::_scaled_dot_product'), op),
                transfers=dict(h2d_count=1))
            t.write(self.root/'arithmetic.json', {})
            check['arithmetic'] = dict(checks=p.digest({}), modules=196, rows=[512]*6+[383, 1])
        return check

    def window(self, name, block, keys):
        config = a.BY_NAME[name]
        gain = 1 + (.15 if self.method != 'baseline' else -.04)*config.features_device
        gain += {1: 0, 2: .07, 4: .08}[config.threads]
        if config.ahead and block != 'long':
            gain += .12 if self.method != 'baseline' else -.03
        if self.method == 'dart':
            gain = 1
        return dict(config=name, block=block, seconds=len(keys)/gain,
                    rows=[metric(self.method, k, False) for k in keys])


class DryRun(unittest.TestCase):
    def setUp(self):
        self.folder = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.stdout = StringIO()
        self.enterContext(redirect_stdout(self.stdout))
        self.root = self.folder/'private'
        self.args = Namespace(gpu=2, minutes=300, name='synthetic')
        self.enterContext(patch.object(a, 'source_map', return_value={'trial': p.digest('cpu')}))
        self.enterContext(patch.object(launch, 'reviewed_plan', side_effect=a.plan))
        self.enterContext(patch.object(launch, 'attempt', return_value=self.root))
        self.enterContext(patch.object(p, 'ROOT', self.folder))
        self.enterContext(patch.object(p.audit, 'checkout_identity', return_value=dict(head='1'*40, dirty=False)))
        self.enterContext(patch.object(t, 'processor', return_value=None))
        self.enterContext(patch.object(t, 'load', return_value=(True,)*4))
        self.enterContext(patch.object(launch, 'supervise', side_effect=self.simulate))
        self.stop = None

    def simulate(self, root, gpu, deadline, status):
        status.update(status=0, host_peak=9999, device_peak_sampled=100, compute_samples=35)
        device = dict(environment=p.read(p.SMOKE/'gate.json')['environment'], gpu_uuid_hash=p.digest(gpu),
                      packages=p.read(p.SMOKE/'protocol.json')['environment']['packages'],
                      total=40*t.GIB, limit=36*t.GIB, identities=dict.fromkeys(
                          ('preflight', 'bf16', 'w8', 'policy', 'videos', 'gate'), '1'*64))
        device['identities'].update(a.frozen_ids())
        t.write(root/'device.json', device)
        trial = Synthetic(root, dict(policy={}, retention=.1, model_paths=dict(qat_w8='', released_bf16='')),
                          {}, device['limit'])
        original = trial.run

        def run(job):
            if job['stage'] == self.stop:
                raise InterruptedError('Synthetic failure')
            return original(job)

        trial.run = run
        launch.execute(root, a.plan(), trial)

    def bundle(self):
        folder, = (self.folder/'reports/video_inference_optimization').iterdir()
        return folder

    def test_complete_replay_handoff(self):
        launch.run(self.args)
        state = audit.verify(self.bundle())
        self.assertEqual(state['winners'], dict(baseline='C2', fastv='B+C2+D', dart='A',
                                                sparsevlm='B+C2+D', unpruned_w8='B+C2+D'))
        self.assertIn('[baseline B] REJECT B vs A', self.stdout.getvalue())
        self.assertIn('[fastv D] CARRY B+C2+D', self.stdout.getvalue())
        with self.assertRaises(FileExistsError):
            launch.run(self.args)
        with patch.object(a, 'source_map', return_value={}), self.assertRaisesRegex(ValueError, 'source'):
            audit.verify(self.bundle())

    def test_partial_and_tampering(self):
        self.stop = 'D'
        with self.assertRaises(InterruptedError):
            launch.run(self.args)
        folder = self.bundle()
        state = audit.verify(folder)
        self.assertEqual((state['completed'], state['status'], state['winners']), (3, 'incomplete', None))
        self.assertEqual(state['failure']['job']['stage'], 'D')
        path = folder/'stage-01.json'
        path.write_bytes(path.read_bytes()+b' ')
        with self.assertRaisesRegex(ValueError, 'hash'):
            audit.verify(folder)
        manifest = p.read(folder/'manifest.json')
        manifest['files'][path.name] = audit.inventory(path)
        manifest['status'] = 'complete'
        (folder/'manifest.json').write_bytes(p.audit.encode(manifest))
        with self.assertRaisesRegex(ValueError, 'Incomplete'):
            audit.verify(folder)

    def test_reject_rehashed_semantic_drift(self):
        launch.run(self.args)
        for i, mutate in [
            (1, lambda r: r['decision'].update(carry='B')),
            (1, lambda r: r['evidence']['checks'][0]['max_abs'].update(mask=1)),
            (1, lambda r: r['evidence']['checks'][0].update(scaled_logit_error=[.5, 0])),
            (2, lambda r: r['evidence']['inputs']['C2'][0].update(identity='2'*64)),
            (2, lambda r: r['evidence']['rounds'][0].reverse()),
            (3, lambda r: r['evidence']['rounds'][1][0]['rows'][1].update(identity='3'*64)),
            (4, lambda r: r['evidence']['rounds'][0][0]['rows'][0].update(peak_allocated=37*t.GIB)),
            (5, lambda r: r['evidence']['checks'][0]['arithmetic'].update(modules=195)),
            (5, lambda r: r['evidence']['checks'][0]['kernels']['operators']['trial.QATW8Linear.forward'].update(calls=0)),
            (9, lambda r: r['job'].update(configs=['A'])),
            (10, lambda r: r['evidence']['checks'][0]['rows'][0].update(packed_calls=0)),
            (12, lambda r: r['evidence']['rounds'][0][0]['rows'][0]['events'].pop()),
        ]:
            with self.subTest(stage=i), self.assertRaises(ValueError):
                records = [p.read(path) for path in sorted(self.root.glob('stage-*.json'))]
                mutate(records[i])
                audit.replay(records, 36*t.GIB)


def sleeper(root, cpus, uuid, scratch):
    os.setsid()
    t.write(root/'pid.json', dict(pid=os.getpid(), scratch=scratch))
    time.sleep(30)


class Supervision(unittest.TestCase):
    def test_contention_stops_child(self):
        root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.enterContext(patch.object(launch, 'worker', sleeper))
        self.enterContext(patch.object(launch.runner, 'memory', return_value=60*t.GIB))
        self.enterContext(patch.object(launch.runner, 'ensure_gpu_idle', side_effect=fake_gpu))
        self.enterContext(patch.object(launch.runner, 'gpu_lock', return_value=nullcontext()))
        self.enterContext(patch.object(launch.os, 'sched_getaffinity', return_value=set(range(6))))
        self.enterContext(patch.object(launch.fcntl, 'flock'))
        status = dict(host_peak=0, device_peak_sampled=0, compute_samples=0)
        with patch.object(launch.runner, 'gpu_state',
                          side_effect=lambda g: fake_gpu(g, 1 if (root/'pid.json').exists() else None)):
            with self.assertRaisesRegex(ValueError, 'Another compute'):
                launch.supervise(root, '0', time.monotonic()+15, status)
        info = p.read(root/'pid.json')
        self.assertFalse(Path(info['scratch']).exists())
        with self.assertRaises(ProcessLookupError):
            os.kill(info['pid'], 0)


class Decoder(unittest.TestCase):
    def test_tiny_model_real_measurement_and_selections(self):
        """Run real generation with CPU weights. Only CUDA counters and packed call counts are simulated."""
        import torch
        from evaluation.tests.test_video_trial import ExecutionTests
        from evaluation.tests import check_video_trial as checks
        ExecutionTests.setUpClass()
        fixture = ExecutionTests()
        inputs = fixture.fixture(513)
        model = fixture.model
        policy = dict(feature_reduction=fixture.policy)
        n = int((inputs['input_ids'] == model.config.video_token_id).sum())
        case = dict(groups=7, original_input_visual_tokens=n, input_text_tokens=513-n)
        self.enterContext(patch.object(torch.cuda, 'reset_peak_memory_stats'))
        self.enterContext(patch.object(torch.cuda, 'max_memory_allocated', return_value=100))
        self.enterContext(patch.object(torch.cuda, 'max_memory_reserved', return_value=150))
        original = checks.trace_identity
        self.enterContext(patch.object(checks, 'trace_identity', side_effect=lambda *x: original(*x, kv_bytes=64)))
        with torch.inference_mode():
            for method in (*t.METHODS, *a.TRANSFER):
                counts = dict(fused_calls=0)

                def hook(*_):
                    counts['fused_calls'] += int(method != 'baseline')

                with self.subTest(method=method), model.lm_head.register_forward_hook(hook):
                    pair = [worker.measure((model, counts, None, None), method, inputs, case, config,
                                           policy, 36*t.GIB, True)
                            for config in (a.A, a.BY_NAME['B+C4+D'])]
                    self.assertEqual(pair[0][1]['identity'], pair[1][1]['identity'])
                    checks.compare_tensors(pair[0][2], pair[1][2], method, same_vision=True)
                    self.assertEqual(pair[0][1]['events'], pair[1][1]['events'])
                    self.assertEqual(pair[0][1]['packed_calls'] > 0, method != 'baseline')
                    with patch.object(a, 'controls', return_value={'test': case}):
                        row = dict(pair[0][1], config='A')
                        row['final_kv_bytes'] *= 64  # Tiny model uses 64 bytes per token per layer.
                        audit.metric(method, row, 'test', 36*t.GIB, True)


class ActualWindow(unittest.TestCase):
    def test_ordered_lookahead_and_natural_drift(self):
        import torch
        from types import SimpleNamespace
        from unittest.mock import Mock
        from evaluation.protocols.video_memory_runtime import HostVideoInputs
        self.enterContext(patch.object(torch.cuda, 'synchronize'))
        self.enterContext(patch.object(torch.cuda, 'empty_cache'))
        trial = worker.Trial(None, dict(policy={}), {}, 1)
        trial.worker = (None, None, SimpleNamespace(tokenizer=Mock()), None)
        trial.method, trial.natural = 'baseline', {}
        trial.build = lambda name, k, stop: (HostVideoInputs(case=k), None, dict(total=.001))
        self.enterContext(patch.object(worker, 'measure', side_effect=lambda w, m, inputs, *args:
            ([0], dict(identity=p.digest(inputs['case']), first_logits_seconds=0.), None)))
        for block in a.QUEUES:
            keys = [a.key(*pair) for pair in a.BLOCKS[block]]
            for name in ('A', 'B+C2+D'):
                result = trial.window(name, block, keys)
                self.assertEqual([row['case'] for row in result['rows']], keys)
            trial.natural[keys[0]] = 'invalid'
            with self.assertRaisesRegex(ValueError, 'Natural'):
                trial.window('D', block, keys)
