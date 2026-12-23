"""Local CPU checks for the combined launcher and the private-to-curated boundary."""
import argparse
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from experiments.video_inference_optimization import run_validation as run
from evaluation.protocols import postquant_images as p, postquant_videos as v, video_trial as t
from evaluation.protocols.video_trial_profile import summarize
from evaluation.tests.check_video_trial import check_arithmetic


def simulate_worker(args):
    """Emit small synthetic v1 files. Exercise the actual readers, hashes and validators."""
    root = run.runner.bound_name(args.name)
    root.mkdir(exist_ok=False)
    spec = t.protocol(args.candidate, v.screen(p.read(p.STATIC/'protocol.json')))
    sha = p.digest('fixture')
    spec.update(preflight=sha, bf16=sha, w8=sha, policy=sha, parent_gate=sha)
    cpu = dict(identity=sha, stages=dict(total=1.))
    inputs = {m:[dict(reference=cpu, candidate=cpu)]*4 for m in t.METHODS}
    status = dict(status=0, elapsed=5, seconds_allowed=args.minutes*60, host_limit=args.host_gib*t.GIB,
                  host_peak=100, device_peak_sampled=512, gpu_uuid_hash=sha)
    t.write(root/'protocol.json', spec)
    t.write(root/'inputs.json', inputs)
    t.write(root/'exit.json', status)
    if args.action == 'pilot':
        t.write(root/'device.json', dict(environment=p.read(p.SMOKE/'gate.json')['environment'],
                                        total=10240, limit=9216))
        chunk = spec['execution']['chunk']
        records = {str(i): [dict(input_shape=[1,n,128], weight_reconstruction=dict(passed=True),
                    packed_vs_fp32=dict(passed=True)) for n in [chunk]*(3455//chunk)+[3455%chunk, 1]]
                   for i in range(196)}
        t.write(root/'arithmetic.json', records)
        # Match the observed server profile, including zero CPU time on an active KV scope.
        operators = {'trial.DynamicLayer.update': dict(calls=94, cpu_us=0, device_us=5113.823000000091),
                     'trial.chunk_attention_mask': dict(calls=66, cpu_us=31848.136, device_us=856.707),
                     'aten::_scaled_dot_product_test': dict(calls=1, cpu_us=1.)}
        if run.trial.PROFILE_SOURCE in spec['sources']:
            for key, old in operators.items():
                flags = dict(annotation=key.startswith('trial.'), legacy=False)
                host = dict(flags, calls=old['calls'], cpu_us=old['cpu_us'] or 1200., device_us=0.)
                gpu = dict(flags, calls=old['calls'], cpu_us=0., device_us=old.get('device_us', 0.))
                operators[key] = summarize(dict(cpu=[host], cuda=[gpu]))
        for method in t.METHODS:
            rows, checks, rounds = [], [], []
            for i, case in enumerate(spec['cases']):
                n = case['original_input_visual_tokens']
                item = dict(identity=sha, output_text_tokens=2, peak_allocated=10, peak_reserved=12,
                            packed_calls=int(method=='fastv'), model_seconds=1.,
                            input_visual_tokens=n if method=='baseline' else round(n*.1))
                rows.append(dict(item, request_seconds=2., cpu_seconds=1., wait_seconds=.5, ttft_seconds=1.,
                                 serial_service_seconds=2., host_peak_rss=100, prompt='PRIVATE TEST'))
                fixed = dict(item, kernels=dict(operators=operators, transfers=dict(h2d_count=1)))
                check = dict(reference=fixed, candidate=fixed,
                             max_abs=dict(positions=0, mask=0, features=[0]*4, logits=[0]*2))
                if method == 'fastv' and i == 1:
                    check['arithmetic'] = check_arithmetic(records, list(records), chunk, 3455)
                t.write(root/f'{method}-fixed-{i}.json', check)
                checks.append(check)
            for i, order in enumerate(t.ORDER):
                pair = {}
                for side in order:
                    pair[side] = dict(rows=rows, seconds=10. if side=='reference' else 8.)
                    t.write(root/f'{method}-{i}-{side}.json', pair[side])
                rounds.append(pair)
            t.write(root/(method+'.json'), dict(wall_seconds=5., setup_seconds=1., diagnostic_seconds=1.,
                                                  rounds=rounds, checks=checks))
    t.write(root/'receipt.json', dict(action=args.action, files={
        f.name:p.audit.sha(f) for f in root.glob('*.json')}))


class Validation(unittest.TestCase):
    def setUp(self):
        self.folder = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.args = argparse.Namespace(gpu=0, host_gib=48, minutes=120, name='fresh', include_lookahead=None,
                                       reviewed_vision_4=None, candidates=['reader', 'mask'])
        self.enterContext(patch.object(run, 'HERE', self.folder))
        self.enterContext(patch.object(p, 'ROOT', self.folder))
        self.enterContext(patch.object(t, 'sources', return_value={
            'test':p.digest('test'), run.trial.PROFILE_SOURCE:p.digest('new profiler')}))
        self.enterContext(patch.object(p, 'review', return_value=(None,p.read(p.STATIC/'protocol.json'),None)))
        self.enterContext(patch.object(v, 'review'))
        self.enterContext(patch.object(run.runner, 'ROOT', run.attempt(self.args.name)))
        self.enterContext(redirect_stdout(StringIO()))

    def bundle(self):
        folder, = (self.folder/'reports/video_inference_optimization').iterdir()
        return folder

    def test_menu_and_dependencies(self):
        self.assertEqual(set(run.DEFAULT), set(t.CANDIDATES)-{'lookahead','vision-8'})
        for bad in ([], ['reader']*2, ['lookahead'], ['mask'], ['vision-4'], ['vision-8'], ['prefill-2048']):
            with self.assertRaises(ValueError):
                run.selection(bad, None)
        self.assertEqual(run.selection(['vision-8'], 'reviewed'), ['vision-8'])
        self.assertEqual(run.selection(['vision-4','vision-2'], None), ['vision-2','vision-4'])
        for name in ('..', 'sub/dir', '/tmp'):
            with self.assertRaises(ValueError):
                run.attempt(name)

    def test_complete_default_and_reviewed_extension(self):
        self.args.candidates = run.DEFAULT
        with patch.object(run.runner, 'supervise', side_effect=simulate_worker) as call:
            run.run(self.args)
            self.assertEqual(call.call_count, 2*len(run.DEFAULT))
            self.assertEqual(run.verify(self.bundle())['completed'], list(run.DEFAULT))
            self.args.name = 'extension'
            self.args.candidates = ['vision-8']
            self.args.reviewed_vision_4 = 'fresh'
            with patch.object(run.runner, 'ROOT', run.attempt(self.args.name)):
                run.run(self.args)
        self.assertEqual(p.read(run.attempt('extension')/'result.json')['completed'], ['vision-8'])

    def test_wrong_input_candidate_blocks_gpu(self):
        def wrong(args):
            args.candidate = 'threads-2'
            simulate_worker(args)
        with patch.object(run.runner, 'supervise', side_effect=wrong) as call:
            with self.assertRaisesRegex(ValueError, 'Wrong input comparison'):
                run.run(self.args)
            self.assertEqual(call.call_count, 1)
        self.assertEqual(run.verify(self.bundle())['completed'], [])

    def test_roundtrip_with_legacy_and_tampering(self):
        self.args.include_lookahead = 'existing'
        with patch.object(run, 'LEGACY', self.folder), patch.object(run.runner, 'supervise',
                                                                    side_effect=simulate_worker) as call:
            with patch.object(run.runner, 'ROOT', self.folder), \
                    patch.object(t, 'sources', return_value=run.trial.previous_sources(t.sources())):
                simulate_worker(argparse.Namespace(name='existing', candidate='lookahead', action='pilot',
                                                   minutes=60, host_gib=48))
            run.run(self.args)
            self.assertEqual([(a.args[0].name, a.args[0].gpu) for a in call.call_args_list],
                             [('reader-inputs',None), ('reader-pilot','0'), ('mask-inputs',None), ('mask-pilot','0')])
            with self.assertRaises(FileExistsError):
                run.run(self.args)
        folder = self.bundle()
        self.assertEqual(run.verify(folder)['status'], 'complete')
        self.assertEqual(len(list(folder.iterdir())), 4)
        op = run.reference_costs(p.read(folder/'reader.json'))['append-kv']
        self.assertEqual((op['calls'], op['cpu_us'], op['device_us']), (94, 1200., 5113.823000000091))
        self.assertEqual(op['rows']['cuda'][0]['cpu_us'], 0.)
        older = run.trial.previous_sources(t.sources())
        legacy = dict(contract=run.V2_CONTRACT, sources=dict(launcher=run.V2_LAUNCHER, trial=p.digest(older)))
        self.assertTrue(run.valid_sources(legacy))
        self.assertFalse(run.valid_sources(dict(legacy, contract=run.CONTRACT)))
        with patch.object(t, 'sources', return_value=dict(t.sources(), test=p.digest('drift'))):
            self.assertFalse(run.valid_sources(legacy))
        self.assertNotIn('PRIVATE TEST', (folder/'reader.json').read_text())
        with (folder/'mask.json').open('ab') as stream:
            stream.write(b' ')
        with self.assertRaisesRegex(ValueError, 'hash'):
            run.verify(folder)

    def test_stop_on_failed_input_and_export_prefix(self):
        def fail(args):
            if args.candidate == 'mask':
                raise ValueError('private error')
            simulate_worker(args)
        with patch.object(run.runner, 'supervise', side_effect=fail) as call:
            with self.assertRaisesRegex(ValueError, 'private error'):
                run.run(self.args)
            self.assertEqual(call.call_count, 3)
        manifest = run.verify(self.bundle())
        self.assertEqual(manifest['completed'], ['reader'])
        self.assertEqual(manifest['status'], 'incomplete')
        self.assertEqual(manifest['phase'], 'inputs')
        self.assertNotIn('private error', str(manifest))
        with (run.attempt('fresh')/'reader-inputs'/'inputs.json').open('ab') as stream:
            stream.write(b' ')
        with self.assertRaisesRegex(ValueError, 'bytes'):
            run.validate_pair(run.attempt('fresh'), 'reader')

    def test_deadline_no_extension(self):
        with patch.object(run.time, 'monotonic', return_value=100), patch.object(run.runner, 'supervise') as call:
            with self.assertRaisesRegex(ValueError, 'exhausted'):
                run.phase(self.args, 'reader', 'inputs', 159)
            call.assert_not_called()
            run.phase(self.args, 'reader', 'inputs', 225)
            self.assertEqual(call.call_args.args[0].minutes, 2)
            run.phase(self.args, 'reader', 'pilot', 9000)
            self.assertEqual(call.call_args.args[0].minutes, 60)

    def test_profile_time_requires_calls_and_a_real_measurement(self):
        def check(**scope):
            run.require_cost({'append-kv':scope}, 'append-kv')
        check(calls=94, cpu_us=0, device_us=5113.823000000091)
        check(calls=94, cpu_us=2, device_us=0)
        for invalid in ({}, dict(calls=0, cpu_us=0, device_us=123), dict(calls=True, cpu_us=1),
                        dict(calls=94, cpu_us=0, device_us=0), dict(calls=94, cpu_us=0),
                        dict(calls=94, cpu_us=1, device_us=-1), dict(calls=94, cpu_us=0, device_us=float('inf')),
                        dict(calls=94, cpu_us=float('nan'), device_us=123)):
            with self.subTest(invalid=invalid), self.assertRaisesRegex(ValueError, 'reference cost'):
                check(**invalid)
        with self.assertRaisesRegex(ValueError, 'v1'):
            run.require_cost({'append-kv':dict(calls=94, cpu_us=0, device_us=5113.)}, 'append-kv', legacy=True)

    def test_unmeasured_cost_blocks_dependent_trial(self):
        with patch.object(run.runner, 'supervise', side_effect=simulate_worker) as call, \
                patch.object(run, 'reference_costs', return_value={'mask':dict(calls=66, cpu_us=0, device_us=0)}):
            with self.assertRaisesRegex(ValueError, 'reference cost'):
                run.run(self.args)
            self.assertEqual(call.call_count, 2)
        self.assertEqual(run.verify(self.bundle())['phase'], 'admission')


if __name__ == '__main__':
    unittest.main()
