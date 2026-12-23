"""CPU-only two-device scheduling, worker isolation, failure and evidence checks."""
from argparse import Namespace
from contextlib import nullcontext, redirect_stdout
from io import StringIO
import os
from pathlib import Path
import tempfile
import time
import unittest
from unittest.mock import patch

from evaluation.protocols import postquant_images as p, postquant_videos as v, video_trial as t
from experiments.video_inference_optimization import parallel_workers as workers, run_parallel as parallel
from experiments.video_inference_optimization import run_validation as single


def fake_gpu(gpu, pid=None):
    return dict(device=f'{gpu}, GPU-test-{gpu}, {workers.expected_gpu()}, 10, 40536',
                processes=f'{pid}, python, 10' if pid else '')


def probe(root, args, cpus, uuid, scratch):
    """Exercise actual spawned-worker setup with a file barrier in place of GPU work."""
    def stand_in(path, flags):
        os.setsid()
        t.write(path/'env.json', dict(pid=os.getpid(), cpus=sorted(os.sched_getaffinity(0)),
            visible=os.environ['CUDA_VISIBLE_DEVICES'], scratch=os.environ['TMPDIR'],
            cache=os.environ['TRITON_CACHE_DIR'], bound=str(workers.runner.bound_name(flags.inputs))))
        t.write(path/'protocol.json', dict(sources={}))
        until = time.monotonic()+15
        while not (path/'observed').is_file():
            if time.monotonic() > until:
                raise RuntimeError('Peer did not overlap')
            time.sleep(.02)
        if (path.parent/'fail').exists():
            if flags.gpu == '4':
                raise RuntimeError('synthetic failure')
            time.sleep(30)
    with patch.object(workers.runner, 'worker', stand_in):
        workers.worker(root, args, cpus, uuid, scratch)


class Parallel(unittest.TestCase):
    def setUp(self):
        self.folder = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.enterContext(redirect_stdout(StringIO()))
        self.gpus = ['4','2']
        self.jobs = {'4':'reader', '2':'threads-2'}
        self.enterContext(patch.object(workers.runner, 'memory', return_value=101*t.GIB))
        self.enterContext(patch.object(workers.runner, 'ensure_gpu_idle', side_effect=fake_gpu))

    def test_schedule_and_dependencies(self):
        pairs = parallel.schedule(self.gpus, single.DEFAULT)
        self.assertEqual(len(pairs), 8)
        self.assertEqual({n for pair in pairs for n in pair.values()}, set(single.DEFAULT))
        self.assertEqual([pair['4'] for pair in pairs[-2:]], ['prefill-1024','prefill-2048'])
        self.assertEqual([pair['2'] for pair in pairs[-2:]], ['vision-2','vision-4'])
        for bad in [['2','2'], ['0'], ['-1','2'], ['0','2','4']]:
            with self.assertRaises(ValueError):
                parallel.schedule(bad, single.DEFAULT)
        for subset in (['vision-4'], ['vision-8'], ['reader','mask'], ['prefill-2048']):
            with self.assertRaises(ValueError):
                parallel.schedule(self.gpus, subset)

    def test_scarce_resources_and_duplicate_physical_gpu(self):
        with self.assertRaises(ValueError):
            workers.cpu_sets(range(7))
        with patch.object(workers.runner, 'memory', return_value=100*t.GIB), self.assertRaises(ValueError):
            workers.admission(48)
        def alias(gpu):
            result = fake_gpu(gpu)
            result['device'] = result['device'].replace('GPU-test-'+gpu,'GPU-same')
            return result
        with patch.object(workers.runner, 'ensure_gpu_idle', side_effect=alias), \
                patch.object(workers.runner, 'gpu_lock', return_value=nullcontext()), \
                patch.object(workers.os, 'sched_getaffinity', return_value=set(range(8))), \
                patch.object(workers.fcntl, 'flock'), self.assertRaisesRegex(ValueError, 'distinct'):
            with workers.allocation(self.gpus, 48):
                self.fail('Duplicate device admitted')

    def phase(self, action):
        cpus = sorted(os.sched_getaffinity(0))
        allocation = ({g:workers.device(g, fake_gpu(g)) for g in self.gpus},
                      {g:[cpus[i % len(cpus)]] for i,g in enumerate(self.gpus)}, [])
        def observe(g):
            paths = [self.folder/(n+'-'+action) for n in self.jobs.values()]
            if not all((path/'env.json').is_file() and (path/'protocol.json').is_file() for path in paths):
                return fake_gpu(g)
            for path in paths:
                (path/'observed').touch()
            pid = p.read(self.folder/(self.jobs[g]+'-'+action)/'env.json')['pid']
            return fake_gpu(g, pid if action == 'pilot' else None)
        with patch.object(workers, 'worker', probe), patch.object(t, 'sources', return_value={}), \
                patch.object(workers.runner, 'gpu_state', side_effect=observe):
            workers.phase(self.folder, self.jobs, action, allocation, 48, time.monotonic()+120, {})
        return allocation

    def test_concurrent_processes_and_isolation(self):
        for action in ('inputs','pilot'):
            _, cpus, _ = self.phase(action)
            envs = []
            for g, name in self.jobs.items():
                path = self.folder/(name+'-'+action)
                env = p.read(path/'env.json')
                envs.append(env)
                self.assertEqual(env['visible'], 'GPU-test-'+g if action == 'pilot' else '')
                self.assertEqual(env['cpus'], cpus[g])
                self.assertEqual(env['bound'], str(self.folder/(name+'-inputs')))
                self.assertFalse(Path(env['scratch']).exists())
                self.assertEqual(p.read(path/'receipt.json')['action'], action)
            for key in ('scratch', 'pid', 'cache'):
                self.assertNotEqual(envs[0][key], envs[1][key])

    def test_failure_cancels_peer_and_releases_scratch(self):
        (self.folder/'fail').touch()
        with self.assertRaisesRegex(ValueError, 'failed'):
            self.phase('inputs')
        for name in self.jobs.values():
            folder = self.folder/(name+'-inputs')
            self.assertNotEqual(p.read(folder/'exit.json')['status'], 0)
            self.assertFalse((folder/'receipt.json').exists())
            self.assertFalse(Path(p.read(folder/'env.json')['scratch']).exists())

    def test_interruption_and_deadline(self):
        with self.assertRaises(InterruptedError):
            workers.check_stop([2], time.monotonic()+1)
        with self.assertRaises(TimeoutError):
            workers.check_stop([], time.monotonic()-1)

    def simulate(self, root, jobs, action, allocation, host, deadline, checkout):
        from experiments.video_inference_optimization.test_validation import simulate_worker
        for gpu, name in jobs.items():
            args = Namespace(action=action, candidate=name, name=name+'-'+action, host_gib=host, minutes=60)
            with patch.object(single.runner, 'ROOT', root):
                simulate_worker(args)
            folder = root/args.name
            status = dict(p.read(folder/'exit.json'), cpu_cores=4, compute_samples=20, paired_compute_samples=10,
                          gpu_uuid_hash=p.digest('GPU-test-'+gpu) if action=='pilot' else None)
            (folder/'exit.json').write_bytes(p.audit.encode(status))
            receipt = p.read(folder/'receipt.json')
            receipt['files']['exit.json'] = p.audit.sha(folder/'exit.json')
            (folder/'receipt.json').write_bytes(p.audit.encode(receipt))

    def execute(self, phase, *, previous=None, lookahead=None):
        args = Namespace(gpus=self.gpus, name='continued' if previous else 'example', candidates=single.DEFAULT,
                         include_lookahead=lookahead, continue_from=previous,
                         minutes=360, host_gib=48)
        allocation = ({g:workers.device(g, fake_gpu(g)) for g in self.gpus},
                      {'4':list(range(4)), '2':list(range(4,8))}, [])
        for target, attr, value in [(single,'HERE',self.folder), (p,'ROOT',self.folder)]:
            self.enterContext(patch.object(target, attr, value))
        dependencies = {'test':p.digest('test')}
        if not previous and parallel.CONTRACT != parallel.V1_CONTRACT:
            dependencies[single.trial.PROFILE_SOURCE] = p.digest('new profiler')
        self.enterContext(patch.object(t, 'sources', return_value=dependencies))
        self.enterContext(patch.object(p,'review',return_value=(None,p.read(p.STATIC/'protocol.json'),None)))
        self.enterContext(patch.object(v,'review'))
        if lookahead:
            from experiments.video_inference_optimization.test_validation import simulate_worker
            self.enterContext(patch.object(single, 'LEGACY', self.folder))
            with patch.object(single.runner, 'ROOT', self.folder):
                simulate_worker(Namespace(candidate='lookahead', name=lookahead, action='pilot',
                                          minutes=60, host_gib=48))
        with patch.object(workers,'allocation',return_value=nullcontext(allocation)), \
                patch.object(workers,'phase',side_effect=phase):
            parallel.run(args)

    def test_full_bundle_and_reassigned_gpu(self):
        self.execute(self.simulate)
        folder, = (self.folder/'reports/video_inference_optimization').iterdir()
        manifest = parallel.verify(folder)
        self.assertEqual(manifest['completed_pairs'], 8)
        self.assertEqual(len(manifest['files']), 16)
        self.assertNotIn('PRIVATE TEST', (folder/'reader.json').read_text())
        manifest['uuid_hashes']['4'] = p.digest('changed')
        (folder/'manifest.json').write_bytes(p.audit.encode(manifest))
        with self.assertRaisesRegex(ValueError,'GPU mismatch'):
            parallel.verify(folder)

    def test_recover_v1_admission_and_verify_combined_bundle(self):
        # Recreate the previous controller's admission policy and immutable source identities.
        real_sources = parallel.sources
        def old_sources():
            return dict(real_sources(), controller=parallel.V1_CONTROLLER, launcher=single.V1_LAUNCHER)
        original = single.require_cost
        def old_admission(costs, name, **_):
            original(costs, name, legacy=True)
        with patch.object(parallel, 'CONTRACT', parallel.V1_CONTRACT), \
                patch.object(parallel, 'sources', side_effect=old_sources), \
                patch.object(single, 'require_cost', side_effect=old_admission):
            with self.assertRaisesRegex(ValueError, 'v1 reference CPU time'):
                self.execute(self.simulate, lookahead='historical')
        old, = (self.folder/'reports/video_inference_optimization').iterdir()
        self.assertEqual(parallel.verify(old)['completed_pairs'], 5)
        with self.assertRaisesRegex(ValueError, 'Cannot mix profiler versions'):
            parallel.read_prefix(dict(sources=dict(trial=p.digest('new profiler'))), 'example')
        root = single.attempt('example')
        before = {f:p.audit.sha(f) for f in root.rglob('*.json')}
        dispatched = []
        def track(root, jobs, action, *args):
            if action == 'pilot':
                dispatched.append(tuple(jobs.values()))
            self.simulate(root, jobs, action, *args)
        self.execute(track, previous='example')
        self.assertEqual(dispatched, list(parallel.PAIRS[5:]))
        self.assertEqual(before, {f:p.audit.sha(f) for f in root.rglob('*.json')})
        new, = set(old.parent.iterdir())-{old}
        manifest = parallel.verify(new)
        self.assertEqual(manifest['status'], 'complete')
        self.assertEqual(set(manifest['files']), {n+'.json' for n in (*single.DEFAULT, 'lookahead')})
        self.assertEqual(len(manifest['prior']['receipts']), 10)
        self.assertNotIn('prior_attempt', manifest)
        with (root/'reader-pilot'/'fastv.json').open('ab') as stream:
            stream.write(b' ')
        with self.assertRaisesRegex(ValueError, 'bytes'):
            parallel.read_prefix(manifest, 'example')
        old_state = p.read(root/'result.json')
        old_state['sources']['supervisor'] = '0'*64
        self.assertFalse(parallel.valid_sources(old_state))

    def test_partial_bundle_and_no_further_dispatch(self):
        actions = []
        def fail_second(root, jobs, action, *args):
            actions.append(action)
            if len(actions)==3:
                raise ValueError('stopped')
            self.simulate(root, jobs, action, *args)
        with self.assertRaisesRegex(ValueError, 'stopped'):
            self.execute(fail_second)
        self.assertEqual(actions, ['inputs','pilot','inputs'])
        folder, = (self.folder/'reports/video_inference_optimization').iterdir()
        manifest = parallel.verify(folder)
        self.assertEqual(manifest['status'], 'incomplete')
        self.assertEqual(manifest['completed_pairs'], 1)
        self.assertEqual(set(manifest['files']), {'reader.json','threads-2.json'})
