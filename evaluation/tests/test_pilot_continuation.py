"""Synthetic saved-artifact tests; no Torch/model/data/GPU needed."""
import copy
from contextlib import nullcontext
import json
from pathlib import Path
from types import SimpleNamespace
import socket
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

from evaluation.audits import export_run_audit as audit
from evaluation.protocols import pilot_continuation as follow
from evaluation.protocols.image_pilot import identity

ROOT = Path(__file__).resolve().parents[2]


class ContinuationTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.repo = Path(self.temp.name)
        self.source = self.repo / 'outputs/source/pilot_32'
        self.output = self.repo / 'outputs/followup/pilot_32'
        self.controller = self.repo / 'controller.py'
        self.controller.write_text('# fixture controller\n')
        self.gate = self.repo / 'outputs/gate/report.json'
        self.write(self.gate, dict(status='passed', contract='test'))
        subset = dict(count=2, sample_identity='a' * 64, indices=[0, 1])
        self.policy = dict(w8_runtime='packed', attention='sdpa', fastv_score_layer=1, max_new_tokens=256,
            w8_precision_policy=dict(allow_fp16=False), w8_gate_contract='test',
            w8_gate_sha256=audit.sha(self.gate),
            image_pilot=dict(units_per_suite=32, suites={s: subset for s in follow.SUITES}))
        self.protocol = dict(limit=None, policy=self.policy, code={'controller.py': audit.sha(self.controller)})
        self.rows = []
        for index, suite in enumerate(follow.SUITES):
            for method, ratio in [('baseline', 1.), ('fastv', .5)]:
                row = dict(model='qat_w8', suite=suite, method=method, retention=ratio, status='pending', result=None)
                if index < 3:
                    self.complete(self.source, row)
                self.rows.append(row)
            self.write(self.source / 'datasets' / (suite + '.json'), dict(questions=100))
        self.write(self.source / 'datasets/image_assets.json', dict(hash='b' * 64))
        self.write(self.source / 'qat_w8/model_provenance.json', dict(files_sha256={'weights': 'c' * 64}))
        self.write(self.source / 'protocol.json', self.protocol)
        self.write(self.source / 'comparison.json', dict(rows=self.rows))

    @staticmethod
    def write(path, value):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(value, sort_keys=True) + '\n')

    def complete(self, root, row):
        attempt = root / follow.configuration(row) / 'attempt_test'
        cut = row['suite'] == 'scienceqa' and row['method'] == 'fastv'
        telemetry = []
        answers = []
        for index in range(2):
            truncated = cut and index == 1
            tokens = [7] * 256 if truncated else [7, 9]
            telemetry.append(dict(index=index, fused_w8_calls=392, original_input_visual_tokens=8,
                input_visual_tokens=8 if row['method'] == 'baseline' else 4,
                decoder_layer_visual_tokens=[8] * 4 if row['method'] == 'baseline' else [8, 8, 4, 4],
                generated_token_ids=tokens, selector_seconds=.001, selection_calls=1,
                retained_original_positions=[0, 1], retained_original_visual_ids=[0],
                cache_lengths_by_step=[[9] * 4], final_kv_tokens_by_layer=[9] * 4,
                final_kv_bytes_by_layer=[10] * 4, max_new_tokens=256))
            answers.append(dict(raw='PRIVATE_ANSWER', correct=not truncated, unresolved=truncated,
                generation=dict(truncated=truncated, max_new_tokens=256)))
        job = dict(model=row['model'], suite=row['suite'], method=row['method'], retention=row['retention'],
            policy=self.policy, limit=None, w8_runtime='packed', gpu='0')
        self.write(attempt / 'job.json', job)
        self.write(attempt / 'runtime.json', dict(fused_calls=784, converted_modules=196))
        self.write(attempt / 'results.json', dict(results=answers))
        self.write(attempt / 'exit.json', dict(returncode=0))
        self.write(attempt / 'status.json', dict(host=socket.gethostname()))
        (attempt / 'telemetry.jsonl').write_text(''.join(json.dumps(t) + '\n' for t in telemetry))
        done = dict(count=2, sample_identity='a' * 64, output_cutoffs=int(cut), score_percent=50. if cut else 100.)
        self.write(attempt / 'validated.json', done)
        done.update(attempt=attempt.name, sha256={p.name: audit.sha(p) for p in attempt.iterdir()})
        self.write(attempt.parent / 'COMPLETE.json', done)
        row.update(status='complete', result=done)

    def initialize(self):
        return follow.initialize(self.source, self.output, self.protocol, dict(rows=self.rows), self.repo, [self.controller])

    def test_exactly_six_reused_eight_pending_and_source_bytes_preserved(self):
        before = {str(p.relative_to(self.source)): p.read_bytes() for p in self.source.rglob('*') if p.is_file()}
        _, _, reused, pending = follow.inspect_source(self.source, self.repo)
        self.assertEqual((len(reused), len(pending)), (6, 8))
        frozen = self.initialize()
        self.assertEqual(len(frozen['continuation']['reused']), 6)
        self.assertEqual(frozen['policy'], self.policy)
        self.assertEqual(self.initialize(), frozen)
        for relative, content in before.items():
            self.assertEqual((self.source / relative).read_bytes(), content)
        for row in reused:
            follow.check_cell(self.output, row, frozen)

    def test_wrong_source_code_and_stale_comparison_rejected(self):
        self.controller.write_text('# drift\n')
        with self.assertRaisesRegex(ValueError, 'Source drift'):
            follow.inspect_source(self.source, self.repo)
        self.controller.write_text('# fixture controller\n')
        changed = copy.deepcopy(self.rows)
        changed[0]['result']['score_percent'] = 2.
        self.write(self.source / 'comparison.json', dict(rows=changed))
        with self.assertRaisesRegex(ValueError, 'comparison'):
            follow.inspect_source(self.source, self.repo)

    def test_missing_or_changed_raw_artifact_rejected(self):
        path = self.source / follow.configuration(self.rows[0]) / 'attempt_test/results.json'
        path.write_text('{}')
        with self.assertRaisesRegex(ValueError, 'hash mismatch'):
            self.initialize()
        self.assertFalse(self.output.exists())

    def test_symlink_and_unsafe_import_paths_rejected(self):
        path = self.source / follow.configuration(self.rows[0]) / 'attempt_test/runtime.json'
        other = self.repo / 'alias.json'
        path.rename(other)
        path.symlink_to(other)
        with self.assertRaisesRegex(ValueError, 'Symlink'):
            self.initialize()
        with self.assertRaisesRegex(ValueError, 'separate'):
            follow.initialize(self.source, self.source / 'nested', self.protocol, dict(rows=self.rows), self.repo, [])

    def test_existing_output_cannot_be_repurposed(self):
        self.initialize()
        self.controller.write_text('# different followup\n')
        with self.assertRaisesRegex(ValueError, 'differs'):
            self.initialize()

    def test_missing_imported_marker_cannot_trigger_a_new_gpu_run(self):
        self.initialize()
        (self.output / follow.configuration(self.rows[0]) / 'COMPLETE.json').unlink()
        with self.assertRaises(FileNotFoundError):
            self.initialize()

    def test_exact_gate_discovery_ignores_stale_environment_override(self):
        from evaluation.runners import continue_static_fastv_pilot as runner
        with patch.dict('os.environ', W8_GATE='/missing/stale/report.json'):
            self.assertEqual(runner.original_gate(self.source, audit.sha(self.gate)), self.gate)

    def test_reviewed_source_binding_and_job_counts(self):
        from evaluation.runners import continue_static_fastv_pilot as runner
        spec = dict(source_protocol_identity=identity(self.protocol),
                    source_comparison_identity=identity(dict(rows=self.rows)), reviewed_complete_cells=6, pending_cells=8)
        with patch.object(runner, 'ROOT', self.repo):
            runner.source_plan(spec, self.source)
            with self.assertRaisesRegex(ValueError, 'reviewed evidence'):
                runner.source_plan(dict(spec, source_comparison_identity='f' * 64), self.source)

    def test_cutoff_stats_are_numeric_and_never_promote_quality(self):
        self.initialize()
        review = follow.quality_review(self.output, self.rows)
        self.assertFalse(review['execution_complete'])
        row = next(r for r in review['rows'] if r['suite'] == 'scienceqa' and r['method'] == 'fastv')
        self.assertEqual(row['cutoffs'][0]['longest_identical_run'], 256)
        self.assertFalse(row['cutoffs'][0]['correct'])
        self.assertFalse(review['quality_pass'])
        self.assertNotIn('PRIVATE_ANSWER', json.dumps(review))
        self.assertNotIn('generated_token_ids', json.dumps(review))

    def test_completed_continuation_exports_all_evidence_and_binds_reused_hashes(self):
        frozen = self.initialize()
        rows = copy.deepcopy(self.rows)
        for row in rows:
            if row['status'] == 'pending':
                self.complete(self.output, row)
        self.write(self.output / 'comparison.json', dict(rows=rows))
        quality = follow.quality_review(self.output, rows)
        self.write(self.output / 'quality_review.json', quality)
        self.write(self.output / 'video_cpu_preparation.json', dict(video_gpu_ready=False, human_review_required=True))
        bundle = self.repo / 'reports/run_audits/followup'
        audit.export(self.output, bundle, self.gate, self.repo)
        self.assertTrue(audit.verify(bundle))
        self.assertTrue((bundle / 'quality_review.json').is_file())
        self.assertTrue((bundle / 'video_cpu_preparation.json').is_file())
        text = ''.join(p.read_text() for p in bundle.rglob('*') if p.is_file())
        self.assertNotIn('PRIVATE_ANSWER', text)
        self.assertFalse(json.loads((bundle / 'quality_review.json').read_text())['quality_pass'])
        summary = json.loads((bundle / 'audit.json').read_text())
        self.assertTrue(summary['quality_review_required'])
        self.assertFalse(summary['quality_pass'])
        self.assertEqual((summary['reused_cells'], summary['new_cells']), (6, 8))
        frozen['continuation']['reused'][0]['marker_sha256'] = 'e' * 64
        self.write(self.output / 'protocol.json', frozen)
        with self.assertRaisesRegex(ValueError, 'hash mismatch'):
            audit.export(self.output, self.repo / 'reports/run_audits/bad', self.gate, self.repo)

    def test_local_launcher_plan_needs_no_gpu_assets_or_gate(self):
        result = subprocess.run(['bash', str(ROOT / 'experiments/qat_w8a16_fastv_576_seed42/run_static_followup.sh'), 'plan'],
            env={**__import__('os').environ, 'PYTHON': sys.executable}, capture_output=True, text=True)
        self.assertEqual(result.returncode, 0, result.stderr)
        plan = json.loads(result.stdout)
        self.assertEqual(plan['pending_scored_requests'], 256)
        self.assertEqual(plan['reviewed_complete_cells'], 6)
        self.assertEqual(plan['generation_cap'], 256)

    def simulate_summary(self, output, *_args):
        rows = copy.deepcopy(self.rows)
        for row in rows:
            marker = output / follow.configuration(row) / 'COMPLETE.json'
            if marker.exists():
                row.update(status='complete', result=json.loads(marker.read_text()))
        self.write(output / 'comparison.json', dict(rows=rows))

    def fake_worker(self, command, env, log, attempt, gpu, reservations):
        self.assertEqual(command[-2], '--worker')
        self.assertEqual(env['CUDA_VISIBLE_DEVICES'], '0')
        job = json.loads((attempt / 'job.json').read_text())
        template = next(row for row in self.rows if row['suite'] == 'hallusionbench' and row['method'] == job['method'])
        old = self.source / follow.configuration(template) / 'attempt_test'
        for name in ('runtime.json', 'results.json', 'telemetry.jsonl', 'validated.json', 'status.json'):
            (attempt / name).write_bytes((old / name).read_bytes())
        return 0

    def test_dispatch_runs_only_eight_pending_cells_and_reuses_all_on_resume(self):
        from evaluation.runners import continue_static_fastv_pilot as runner
        from evaluation.runners import run_token_reduction_matrix as matrix
        frozen = self.initialize()
        exp = type('Experiment', (), dict(paths={'qat_w8': self.repo / 'model'}, directory=self.repo))()
        with patch('evaluation.workers.video_runtime.gpu_lock', return_value=nullcontext()), \
             patch('evaluation.workers.video_runtime.ensure_gpu_idle'), \
             patch('evaluation.protocols.gpu_reservation.GPUReservations'), \
             patch('evaluation.protocols.gpu_reservation.run_reserved_worker', side_effect=self.fake_worker) as worker, \
             patch.object(matrix, 'summary', side_effect=self.simulate_summary):
            runner.run_pending(self.output, frozen, self.rows, '0', exp)
            self.assertEqual(worker.call_count, 8)
            runner.run_pending(self.output, frozen, self.rows, '0', exp)
            self.assertEqual(worker.call_count, 8)
        completed = json.loads((self.output / 'comparison.json').read_text())['rows']
        self.assertTrue(follow.quality_review(self.output, completed)['execution_complete'])
        # The known original cutoff survives unchanged; no recovery inference.
        self.assertEqual(sum(r['result']['output_cutoffs'] for r in completed), 1)

    def test_cpu_preflight_requires_matching_environment_populations_and_provenance(self):
        from evaluation.runners import continue_static_fastv_pilot as runner
        from evaluation.runners import run_token_reduction_matrix as matrix
        from evaluation.runners import run_lmms_matrix as lmms
        protocol = copy.deepcopy(self.protocol)
        protocol.update(experiment={'fixture': 1}, environment={'python': 'fixture'}, triton_version='fixture')
        source = [((0,), 'A'), ((1,), 'B')]
        for suite in follow.SUITES:
            self.write(self.source / 'datasets' / (suite + '.json'), dict(questions=2,
                sample_identity=matrix.digest(source), pilot_subset=self.policy['image_pilot']['suites'][suite]))
        provenance = dict(files_sha256={'weights': 'c' * 64})
        self.write(self.source / 'qat_w8/model_provenance.json', dict(provenance, export_validation={}))
        exp = SimpleNamespace(spec=protocol['experiment'], paths={'qat_w8': self.repo / 'model'},
            validate_export=lambda _: {}, provenance=lambda _: dict(provenance))
        from unittest.mock import Mock
        gate_check = Mock()
        with patch.object(matrix, 'Experiment', return_value=exp), \
             patch.object(lmms, 'environment', return_value=protocol['environment']) as env, \
             patch.object(matrix, 'source_check'), patch.object(matrix, 'source_samples', return_value=source), \
             patch.object(matrix, 'dataset_fingerprint', return_value={'hash': 'b' * 64}), \
             patch('evaluation.protocols.image_pilot.build_pilot', return_value=self.policy['image_pilot']), \
             patch('importlib.metadata.version', return_value='fixture'), \
             patch.dict(sys.modules, {'evaluation.protocols.qat_w8_runtime': SimpleNamespace(validate_w8_gate=gate_check)}):
            self.assertIs(runner.preflight(self.source, protocol, self.rows[:6], self.gate, '0'), exp)
            gate_check.assert_called_once()
            env.return_value = {'python': 'changed'}
            with self.assertRaisesRegex(ValueError, 'Environment differs'):
                runner.preflight(self.source, protocol, self.rows[:6], self.gate, '0')

    def test_failed_worker_stops_and_is_never_automatically_retried(self):
        from evaluation.runners import continue_static_fastv_pilot as runner
        from evaluation.runners import run_token_reduction_matrix as matrix
        frozen = self.initialize()
        exp = type('Experiment', (), dict(paths={'qat_w8': self.repo / 'model'}, directory=self.repo))()
        with patch('evaluation.workers.video_runtime.gpu_lock', return_value=nullcontext()), \
             patch('evaluation.workers.video_runtime.ensure_gpu_idle'), \
             patch('evaluation.protocols.gpu_reservation.GPUReservations'), \
             patch('evaluation.protocols.gpu_reservation.run_reserved_worker', return_value=17) as worker, \
             patch.object(matrix, 'summary', side_effect=self.simulate_summary):
            with self.assertRaisesRegex(RuntimeError, 'Worker failed'):
                runner.run_pending(self.output, frozen, self.rows, '0', exp)
            self.assertEqual(worker.call_count, 1)
            with self.assertRaisesRegex(ValueError, 'human review'):
                runner.run_pending(self.output, frozen, self.rows, '0', exp)
            self.assertEqual(worker.call_count, 1)


if __name__ == '__main__':
    unittest.main()
