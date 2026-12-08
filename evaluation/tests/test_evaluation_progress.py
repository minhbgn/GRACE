"""CPU-only progress/liveness tests; simulated states never invoke a GPU/server."""
import contextlib
import io
import json
import logging
import os
from pathlib import Path
import socket
import subprocess
import sys
import tempfile
import time
import unittest
from unittest.mock import patch
import warnings

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from evaluation.protocols.evaluation_progress import ProgressLog
from evaluation.runners.evaluation_health import snapshot


class ProgressTests(unittest.TestCase):
    def test_readable_progress_eta_terminal_status_and_warning_capture(self):
        previous = warnings.showwarning
        with tempfile.TemporaryDirectory() as tmp, contextlib.redirect_stdout(io.StringIO()) as console:
            path = Path(tmp)
            with ProgressLog(path, total=4, interval=60, suite='mmstar') as progress:
                progress.event('generation_start', index=0)
                progress.event('request_complete', completed=1, request_seconds=2.)
                warnings.warn('test diagnostic', RuntimeWarning)
                logging.getLogger('test-progress').warning('test library warning')
            status = json.loads((path / 'status.json').read_text())
            self.assertEqual(status['status'], 'completed')
            self.assertEqual(status['completed'], 1)
            self.assertEqual(status['warnings'], 2)
            self.assertEqual(status['eta_seconds'], 6.)
            log = (path / 'progress.log').read_text()
            self.assertIn('completed=1/4', log)
            self.assertIn('RuntimeWarning: test diagnostic', log)
            self.assertIn('test library warning', log)
            self.assertIn('request_complete', console.getvalue())
        self.assertIs(warnings.showwarning, previous)

    def test_uncaught_failure_records_full_traceback_and_restores_handlers(self):
        handlers = list(logging.getLogger().handlers)
        with tempfile.TemporaryDirectory() as tmp, contextlib.redirect_stdout(io.StringIO()):
            path = Path(tmp)
            with self.assertRaisesRegex(ValueError, 'synthetic failure'):
                with ProgressLog(path, interval=60):
                    raise ValueError('synthetic failure')
            status = json.loads((path / 'status.json').read_text())
            self.assertEqual(status['status'], 'failed')
            self.assertEqual(status['errors'], 1)
            self.assertIn('Traceback', (path / 'progress.log').read_text())
        self.assertEqual(logging.getLogger().handlers, handlers)

    def test_heartbeat_thread_does_not_claim_actual_progress(self):
        with tempfile.TemporaryDirectory() as tmp, contextlib.redirect_stdout(io.StringIO()):
            with ProgressLog(tmp, interval=.01) as progress:
                progress.event('loading_model')
                stamp = progress.state['last_progress_unix']
                deadline = time.monotonic() + 2
                while time.monotonic() < deadline:
                    beat = json.loads((Path(tmp) / 'heartbeat.json').read_text())
                    if beat['time_unix'] > stamp:
                        break
                    time.sleep(.01)
                self.assertGreater(beat['time_unix'], stamp)
                self.assertEqual(progress.state['last_progress_unix'], stamp)
                self.assertEqual(progress.state['completed'], 0)
                self.assertIn('progress not guaranteed', (Path(tmp) / 'progress.log').read_text())

    def test_warning_does_not_reset_actual_progress_clock(self):
        with tempfile.TemporaryDirectory() as tmp, contextlib.redirect_stdout(io.StringIO()):
            progress = ProgressLog(tmp)
            progress.event('generation_start')
            stamp = progress.state['last_progress_unix']
            progress.event('python_warning', level='WARNING', message='diagnostic')
            self.assertEqual(progress.state['last_progress_unix'], stamp)
            status = json.loads((Path(tmp) / 'status.json').read_text())
            self.assertEqual(status['active_stage'], 'generation_start')

    def test_worker_load_failure_is_logged_before_runtime_initialization(self):
        from evaluation.runners.run_token_reduction_matrix import worker
        with tempfile.TemporaryDirectory() as tmp, contextlib.redirect_stdout(io.StringIO()):
            job = Path(tmp) / 'job.json'
            job.write_text(json.dumps(dict(model='qat_w8', suite='mmstar', method='fastv', retention=.5, limit=3)))
            with patch('evaluation.runners.run_token_reduction_matrix.worker_body', side_effect=RuntimeError('load failed')):
                with self.assertRaisesRegex(RuntimeError, 'load failed'):
                    worker(job)
            self.assertIn('load failed', (Path(tmp) / 'progress.log').read_text())
            self.assertEqual(json.loads((Path(tmp) / 'status.json').read_text())['status'], 'failed')


class HealthTests(unittest.TestCase):
    def fixture(self, directory):
        with contextlib.redirect_stdout(io.StringIO()):
            progress = ProgressLog(directory, total=3)
            progress.event('generation_start')
            progress.event('heartbeat')
        return progress

    def test_fresh_alive_and_pid_reuse(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)
            self.fixture(path)
            self.assertEqual(snapshot(path)['assessment'], 'no_detected_issue')
            with patch('evaluation.runners.evaluation_health.process_identity', return_value='different-start'):
                report = snapshot(path)
            self.assertEqual(report['workers'][0]['process'], 'missing_or_reused')
            self.assertEqual(report['assessment'], 'investigate')

    def test_stale_heartbeat_and_stalled_progress_are_separate_findings(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)
            progress = self.fixture(path)
            report = snapshot(path, now=progress.started + 1000)
            findings = ' '.join(report['workers'][0]['findings'])
            self.assertIn('STALE_HEARTBEAT', findings)
            self.assertIn('NO_RECENT_STAGE_PROGRESS', findings)
            with contextlib.redirect_stdout(io.StringIO()), patch('time.time', return_value=progress.started + 999):
                progress.event('heartbeat')
            findings = ' '.join(snapshot(path, now=progress.started + 1000)['workers'][0]['findings'])
            self.assertNotIn('STALE_HEARTBEAT', findings)
            self.assertIn('NO_RECENT_STAGE_PROGRESS', findings)

    def test_foreign_host_exit_failure_and_completed_workers(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)
            progress = self.fixture(path)
            status = json.loads((path / 'status.json').read_text())
            status['host'] = 'another-host'
            (path / 'status.json').write_text(json.dumps(status))
            self.assertIn('FOREIGN_HOST', snapshot(path)['workers'][0]['findings'][0])
            (path / 'exit.json').write_text(json.dumps({'returncode': -9}))
            self.assertIn('ERROR_RECORDED', ' '.join(snapshot(path)['workers'][0]['findings']))
            (path / 'exit.json').write_text(json.dumps({'returncode': 0}))
            status.update(status='completed', errors=0)
            (path / 'status.json').write_text(json.dumps(status))
            self.assertEqual(snapshot(path, now=time.time() + 9999)['assessment'], 'no_detected_issue')

    def test_missing_corrupt_and_preprogress_failure_are_not_healthy(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)
            self.assertEqual(snapshot(path)['assessment'], 'no_worker_status')
            (path / 'status.json').write_text('{incomplete')
            self.assertTrue(snapshot(path)['unreadable_status'])
            self.fixture(path)
            (path / 'heartbeat.json').write_text('{incomplete')
            self.assertIn('HEARTBEAT_UNAVAILABLE', ' '.join(snapshot(path)['workers'][0]['findings']))
            (path / 'exit.json').write_text(json.dumps({'returncode': 1}))
            self.assertEqual(snapshot(path)['assessment'], 'investigate')

    def test_cli_json_snapshot_and_protected_evidence(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)
            self.fixture(path)
            command = [sys.executable, str(ROOT / 'evaluation/runners/evaluation_health.py'), str(path), '--json']
            result = subprocess.run(command + ['--save', str(path / 'health_001.json')], capture_output=True, text=True)
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertEqual(json.loads(result.stdout)['assessment'], 'no_detected_issue')
            self.assertTrue((path / 'health_001.json').is_file())
            result = subprocess.run(command + ['--save', str(path / 'status.json')], capture_output=True, text=True)
            self.assertNotEqual(result.returncode, 0)
            self.assertIn('must not overwrite', result.stderr)

    def test_raw_logs_and_snapshots_are_ignored_by_git(self):
        paths = ['experiments/qat_w8a16_fastv_576_seed42/' + name for name in (
            'outputs/gate_001/progress.log', 'outputs/gate_001/events.jsonl',
            'outputs/gate_001/heartbeat.json', 'logs/controller.log', 'health_snapshots/health_001.json')]
        result = subprocess.run(['git', '-C', str(ROOT), 'check-ignore', '--stdin'],
            input='\n'.join(paths) + '\n', capture_output=True, text=True)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(result.stdout.splitlines(), paths)


if __name__ == '__main__':
    unittest.main()
