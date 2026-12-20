"""Exercise terminal Ctrl+C and the real queue's resume policy without a GPU."""
import fcntl
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import time
import unittest

from evaluation.protocols import postquant_images as p

# Keep the actual CLI, matrix lock, pending(), signal handlers and worker cleanup.
# Replace gate computation, model preparation, hardware access and inference.
RUNNER = """
import contextlib, json, os, subprocess, sys, time
from pathlib import Path
from unittest.mock import Mock
from evaluation.runners import run_postquant_images as r
from evaluation.protocols import gpu_reservation
from evaluation.workers import video_runtime

out = Path(sys.argv[sys.argv.index('--output')+1])
r.p.EXP = out.parents[1]
with open('calls', 'a') as log:
    print(json.dumps(sys.argv[1:]), file=log)
mode = os.environ.get('TEST_MODE')
if sys.argv[1] == 'gate':
    if mode == 'gate':
        Path('ready').touch()
        time.sleep(15)
    if mode == 'fail':
        sys.exit(7)
    r.pin(out/'video_gate/report.json', {})
    sys.exit(0)

def prepare(root, *args, **kwargs):
    frozen = dict(video_only=True, videommmu_50=True, retention=.1,
                  videos={s:dict(selected=[{}]*50) for s in r.v.COUNTS})
    r.pin(root/'protocol.json', frozen)
    return frozen, None

def launch(root, frozen, model, task, gpu, device, lock_fd):
    attempt = root/r.p.cell(*task, frozen)/'attempt_new'
    attempt.mkdir(parents=True)
    child = subprocess.Popen(['sleep', '15'], start_new_session=True, pass_fds=(lock_fd,))
    Path('ready').write_text(str(child.pid))
    return child, attempt, task

r.prepare, r.launch = prepare, launch
gpu_reservation.GPUReservations = Mock
video_runtime.gpu_lock = lambda gpu: contextlib.nullcontext()
name = r.read(r.p.SMOKE/'gate.json')['environment']['gpu']
video_runtime.ensure_gpu_idle = lambda gpu: {'device': f'{gpu}, uuid-{gpu}, {name}, 0, 40000'}
if mode != 'dispatch':
    r.run = lambda *args: sys.exit(0)
r.main()
"""


class LauncherTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.exp = self.root / 'experiments' / p.EXP.name
        self.exp.mkdir(parents=True)
        self.out = self.exp / 'outputs/postquant_videos_bf16_w8_r010_videommmu50'
        script = shutil.copy(p.EXP / 'run_video_r010.sh', self.exp)
        self.cmd = ['bash', script]
        runner = self.root / 'evaluation/runners/run_postquant_images.py'
        runner.parent.mkdir(parents=True)
        runner.write_text(RUNNER)
        self.env = dict(os.environ, PYTHONPATH=str(p.ROOT), PYTHONDONTWRITEBYTECODE='1')

    def invoke(self, *args, code=0, mode=''):
        result = subprocess.run([*self.cmd, *args], env=dict(self.env, TEST_MODE=mode),
                                capture_output=True, text=True, timeout=15)
        self.assertEqual(result.returncode, code, result.stdout + result.stderr)
        return result.stdout + result.stderr

    def calls(self):
        return [json.loads(line) for line in (self.root/'calls').read_text().splitlines()]

    def test_explicit_interim_export_only(self):
        stub = self.root/'evaluation/audits/snapshot_video_r010.py'
        stub.parent.mkdir(parents=True)
        for folder in (stub.parent, stub.parent.parent):
            (folder/'__init__.py').touch()
        stub.write_text("import os, sys\nassert len(sys.argv) == 1 and os.environ['CUDA_VISIBLE_DEVICES'] == ''\nprint('interim')\n")
        self.assertIn('interim', self.invoke('export', '--defer-dynamic'))
        self.invoke('export', '--defer-dynamic', 'extra', code=2)
        self.invoke('status', '--defer-dynamic', code=2)
        self.assertFalse((self.root/'calls').exists())
        self.assertFalse(self.out.exists())

    def interrupt(self, mode):
        master, slave = os.openpty()
        self.addCleanup(os.close, master)
        self.addCleanup(os.close, slave)
        with subprocess.Popen(['setsid', '--ctty', *self.cmd, 'start', '2', '--gpus', '4,2'],
                              stdin=slave, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                              text=True, env=dict(self.env, TEST_MODE=mode)) as proc:
            deadline = time.monotonic() + 10
            while not (self.root/'ready').exists() and proc.poll() is None and time.monotonic() < deadline:
                time.sleep(.02)
            os.write(master, b'\x03')
            output, _ = proc.communicate(timeout=10)
            self.assertEqual(proc.returncode, 130, output)
            self.assertIn('Controller stopped', output)

    def test_interrupt_gate_and_gate_failure_never_dispatch(self):
        self.interrupt('gate')
        self.assertFalse((self.out/'video_gate/report.json').exists())
        self.invoke('resume', '2', '--gpus', '3', code=7, mode='fail')
        self.assertEqual([call[0] for call in self.calls()], ['gate', 'gate'])

    def test_interrupt_dispatch_and_resume_on_one_other_gpu(self):
        self.interrupt('dispatch')
        with self.assertRaises(ProcessLookupError):
            os.kill(int((self.root/'ready').read_text()), 0)
        exits = list(self.out.rglob('exit.json'))
        self.assertTrue(exits)
        self.assertTrue(all(p.read(path)['interrupted'] for path in exits))
        self.invoke('resume', '.5', '--gpus', '1', '--defer-dynamic')
        gate, run, resume = self.calls()
        for call in (gate, run, resume):
            self.assertIn('--videommmu-50', call)
        self.assertEqual(gate[-2:], ['--gpus', '4'])
        self.assertEqual(run[-4:], ['--gpus', '4,2', '--budget-hours', '2'])
        self.assertEqual(resume[-5:], ['--gpus', '1', '--budget-hours', '.5', '--defer-dynamic'])
        self.assertNotIn('--retry-failed', resume)
        self.assertEqual(len(list(self.out.glob('controller_*.log'))), 2)

    def test_failed_bf16_attempt_requires_explicit_retry(self):
        path = self.out/'full/released_bf16/videommmu_comprehension/baseline_r100/attempt_old/exit.json'
        path.parent.mkdir(parents=True)
        path.write_text('{"returncode": -9, "interrupted": false}')
        saved = path.read_bytes()
        args = ('resume', '1', '--gpus', '2')
        self.assertIn('Review failed job', self.invoke(*args, code=1))
        self.assertIn('attempt_old None 0/50', self.invoke('status'))
        self.assertIn('Pending in order', self.invoke(*args, '--retry-failed'))
        self.assertEqual(path.read_bytes(), saved)

    def test_bad_allocation_budget_or_live_lock_prevents_startup(self):
        for args in [('1',), ('1','--gpus','1,01'), ('1','--gpus','2,'),
                     ('nan','--gpus','2'), ('0','--gpus','2')]:
            self.invoke('run', *args, code=2 if len(args)==1 else 1)
        self.invoke('resume','1','--gpus','2',code=2)
        lock = self.out/'full/.matrix.lock'
        lock.parent.mkdir(parents=True)
        with lock.open('a') as stream:
            fcntl.flock(stream, fcntl.LOCK_EX)
            self.assertIn('Cannot lock', self.invoke('run','1','--gpus','2',code=1))
        self.assertFalse((self.root/'calls').exists())
