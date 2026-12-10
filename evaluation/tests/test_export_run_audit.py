"""Evidence-handoff checks using synthetic files only; no GPU/packages/assets."""
import copy
import contextlib
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from evaluation.audits import export_run_audit as audit


class ExportTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.repo = Path(self.temp.name)
        self.run = self.repo / 'outputs/paired/smoke_1'
        self.output = self.repo / 'reports/run_audits/test'
        self.gate = self.repo / 'outputs/gate/report.json'
        self.write(self.gate, dict(status='passed', contract='test_contract',
            prompt='PRIVATE_PROMPT', input_ids=[987654321],
            environment=dict(gpu='Test GPU', capability=[8, 0]),
            checks=dict(arithmetic=dict(status='passed', calls=2)),
            real_linear_checks={'decoder.proj': [dict(passed=True, max_abs=.01,
                phase='prefill', actual_dtype='torch.bfloat16', input_shape=[1, 2, 3])]}))
        self.source = self.repo / 'evaluation/source.py'
        self.source.parent.mkdir(parents=True)
        self.source.write_text('# fixture\n')
        self.protocol = dict(limit=1, policy=dict(w8_gate_sha256=audit.sha(self.gate),
            w8_gate_contract='test_contract', w8_runtime='packed',
            w8_precision_policy=dict(allow_fp16=False, model_dtype='torch.bfloat16')),
            environment=dict(packages={'torch': '2.5.1+cu121', 'datasets': '4.8.5'}),
            triton_version='3.1.0', code={'evaluation/source.py': audit.sha(self.source)})
        self.write(self.run / 'protocol.json', self.protocol)
        self.rows = []
        for method, retention in [('baseline', 1.), ('fastv', .5)]:
            config = self.run / 'qat_w8/mmstar' / f'{method}_r{round(retention * 100):03d}'
            attempt = config / 'attempt_fixture'
            job = dict(model='qat_w8', suite='mmstar', method=method,
                       retention=retention, policy=self.protocol['policy'], limit=1,
                       model_path='/private/server/model')
            self.write(attempt / 'job.json', job)
            self.write(attempt / 'runtime.json', dict(fused_calls=5, converted_modules=1,
                modules=[dict(name='decoder.proj', shape=[16, 16], source_log_scale_dtype='torch.float32')]))
            self.write(attempt / 'results.json', dict(predictions=['PRIVATE_PREDICTION']))
            self.write(attempt / 'exit.json', dict(returncode=0))
            self.telemetry(attempt / 'telemetry.jsonl')
            done = dict(count=1, sample_identity='a' * 64, score_percent=100.,
                        telemetry=dict(actual_retention=retention))
            self.write(attempt / 'validated.json', done)
            done.update(attempt=attempt.name, sha256={p.name: audit.sha(p) for p in attempt.iterdir()})
            self.write(config / 'COMPLETE.json', done)
            self.rows.append(dict(model='qat_w8', suite='mmstar', method=method,
                retention=retention, status='complete', result=done, fixed_output_speedup=1.))
        self.write(self.run / 'comparison.json', dict(rows=self.rows))
        self.write(self.run / 'qat_w8/model_provenance.json', dict(path='/private/model',
            files_sha256={'model.safetensors': 'b' * 64}, config=dict(num_hidden_layers=2)))
        self.write(self.run / 'datasets/mmstar.json', dict(questions=1500, sample_identity='c' * 64))
        self.config = self.run / 'qat_w8/mmstar/fastv_r050'
        self.attempt = self.config / 'attempt_fixture'

    @staticmethod
    def write(path, data):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(data) + '\n')

    def telemetry(self, path, **changes):
        row = dict(index=0, selector_seconds=.001, decoder_layer_visual_tokens=[4, 2],
            cache_lengths_by_step=[[8, 6], [9, 7]], retained_original_visual_ids=[0, 2],
            selection_calls=1, retained_original_positions=[0, 1, 2, 4, 6, 7],
            final_kv_tokens_by_layer=[9, 7], final_kv_bytes_by_layer=[100, 80],
            fused_w8_calls=5, generated_token_ids=[987654321], prompt='PRIVATE_TELEMETRY')
        row.update(changes)
        self.write(path, row)

    def refresh(self):
        done = self.rows[1]['result']
        done['sha256'] = {p.name: audit.sha(p) for p in self.attempt.iterdir()}
        self.write(self.config / 'COMPLETE.json', done)
        self.write(self.run / 'comparison.json', dict(rows=self.rows))

    def export(self):
        return audit.export(self.run, self.output, self.gate, self.repo)

    def test_complete_export_keeps_full_numeric_evidence_and_excludes_contents(self):
        manifest = self.export()
        self.assertEqual(audit.verify(self.output), len(manifest['files']))
        contents = '\n'.join(p.read_text() for p in self.output.rglob('*') if p.is_file())
        for secret in ('PRIVATE_PROMPT', 'PRIVATE_PREDICTION', 'PRIVATE_TELEMETRY',
                       '987654321', '/private/server', '/private/model'):
            self.assertNotIn(secret, contents)
        telemetry = json.loads((self.output / 'qat_w8/mmstar/fastv_r050/telemetry-000.jsonl').read_text())
        self.assertEqual(telemetry['cache_lengths_by_step'], [[8, 6], [9, 7]])
        self.assertEqual(telemetry['retained_original_visual_ids'], [0, 2])
        self.assertEqual(telemetry['fused_w8_calls'], 5)
        report = json.loads((self.output / 'audit.json').read_text())
        self.assertTrue(report['rows'][1]['packed_w8_calls_positive'])
        self.assertTrue(report['source_files_at_export']['evaluation/source.py']['matches'])
        self.assertFalse(report['original_model_and_dataset_bytes_rehashed'])
        protocol = json.loads((self.output / 'protocol.json').read_text())
        self.assertEqual(protocol['environment']['packages']['torch'], '2.5.1+cu121')
        self.assertEqual(protocol['triton_version'], '3.1.0')
        completion = json.loads((self.output / 'qat_w8/mmstar/fastv_r050/completion.json').read_text())
        self.assertEqual(completion['attempt'], 'attempt_fixture')
        gate = json.loads((self.output / 'gate.json').read_text())
        self.assertEqual(gate['real_linear_checks']['decoder.proj'][0]['actual_dtype'], 'torch.bfloat16')
        self.assertEqual(gate['real_linear_checks']['decoder.proj'][0]['phase'], 'prefill')
        self.assertIn('qat_w8/mmstar/fastv_r050/attempt_fixture/results.json', manifest['original_files_verified'])

    def test_raw_tampering_fails_before_publishing(self):
        self.write(self.attempt / 'results.json', dict(predictions=['CHANGED']))
        with self.assertRaisesRegex(ValueError, 'hash mismatch'):
            self.export()
        self.assertFalse(self.output.exists())

    def test_dynamic_export_retains_reentry_workload_and_mode_without_text(self):
        destination = self.config.with_name('dynamic_fastv_r050')
        self.config.rename(destination)
        self.config, self.attempt = destination, destination / 'attempt_fixture'
        row = self.rows[1]
        row['method'] = 'dynamic_fastv'
        job = json.loads((self.attempt / 'job.json').read_text())
        job['method'] = 'dynamic_fastv'
        self.write(self.attempt / 'job.json', job)
        self.telemetry(self.attempt / 'telemetry.jsonl', generation_mode='uncached_full_prefix',
            prefix_evaluations=2, prefix_tokens_by_step=[8, 9], recomputed_prefix_tokens=9,
            retained_original_visual_ids_by_step=[[0, 2], [1, 3]],
            retained_original_positions_by_step=[[0, 1, 2, 4, 6, 7], [0, 1, 3, 5, 6, 7]],
            reentered_visual_tokens_by_step=[0, 2], decoder_layer_tokens_by_step=[[8, 6], [9, 7]],
            decoder_token_layer_workload=30, decode_recompute_token_layer_workload=16)
        self.refresh()
        self.export()
        result = json.loads((self.output / 'qat_w8/mmstar/dynamic_fastv_r050/telemetry-000.jsonl').read_text())
        self.assertEqual(result['generation_mode'], 'uncached_full_prefix')
        self.assertEqual(result['retained_original_visual_ids_by_step'], [[0, 2], [1, 3]])
        self.assertEqual(result['decoder_token_layer_workload'], 30)
        self.assertNotIn('generated_token_ids', result)
        report = json.loads((self.output / 'audit.json').read_text())
        self.assertEqual(report['rows'][1]['missing_fastv_fields'], [])

    def test_missing_raw_artifact_fails(self):
        (self.attempt / 'results.json').unlink()
        with self.assertRaises(FileNotFoundError):
            self.export()

    def test_gate_required_and_exact_bytes_bound(self):
        with self.assertRaisesRegex(ValueError, 'requires --gate'):
            audit.export(self.run, self.output, repo=self.repo)
        self.write(self.gate, dict(status='passed', contract='test_contract', changed=True))
        with self.assertRaisesRegex(ValueError, 'hash mismatch'):
            self.export()

    def test_existing_output_never_overwritten(self):
        self.output.mkdir(parents=True)
        with self.assertRaisesRegex(ValueError, 'already exists'):
            self.export()
        self.assertEqual(list(self.output.iterdir()), [])

    def test_stale_summary_fails(self):
        stale = copy.deepcopy(self.rows)
        stale[1]['result']['score_percent'] = 0.
        self.write(self.run / 'comparison.json', dict(rows=stale))
        with self.assertRaisesRegex(ValueError, 'Stale comparison'):
            self.export()

    def test_incomplete_matrix_fails(self):
        self.rows[1]['status'] = 'failed'
        self.write(self.run / 'comparison.json', dict(rows=self.rows))
        with self.assertRaisesRegex(ValueError, 'fully completed'):
            self.export()

    def test_changed_job_policy_fails(self):
        job = json.loads((self.attempt / 'job.json').read_text())
        job['policy'] = dict(w8_runtime='reference')
        self.write(self.attempt / 'job.json', job)
        self.refresh()
        with self.assertRaisesRegex(ValueError, 'does not match'):
            self.export()

    def test_missing_telemetry_and_nonpositive_calls_are_reported_not_certified(self):
        self.telemetry(self.attempt / 'telemetry.jsonl', selector_seconds=None, fused_w8_calls=0)
        self.refresh()
        self.export()
        row = json.loads((self.output / 'audit.json').read_text())['rows'][1]
        self.assertEqual(row['missing_fastv_fields'], ['selector_seconds'])
        self.assertFalse(row['packed_w8_calls_positive'])

    def test_telemetry_coverage_fails(self):
        self.telemetry(self.attempt / 'telemetry.jsonl', index=1)
        self.refresh()
        with self.assertRaisesRegex(ValueError, 'indices'):
            self.export()

    def test_paths_and_symlinks_fail(self):
        for path in ('../outside', '/outside'):
            with self.assertRaisesRegex(ValueError, 'Unsafe'):
                audit.safe(self.run, path)
        original = self.attempt / 'results.json'
        original.unlink()
        original.symlink_to(self.gate)
        with self.assertRaisesRegex(ValueError, 'Symlink'):
            self.export()

    def test_size_guard_leaves_no_bundle(self):
        with patch.object(audit, 'MAX_TOTAL', 1):
            with self.assertRaisesRegex(ValueError, 'exceeds'):
                self.export()
        self.assertFalse(self.output.exists())

    def test_transfer_verifier_rejects_tampering_and_extra_files(self):
        self.export()
        (self.output / 'unexpected.txt').write_text('extra')
        with self.assertRaisesRegex(ValueError, 'unexpected'):
            audit.verify(self.output)
        (self.output / 'unexpected.txt').unlink()
        (self.output / 'comparison.json').write_text('{}')
        with self.assertRaisesRegex(ValueError, 'integrity mismatch'):
            audit.verify(self.output)

    def test_changed_source_after_run_is_visible_not_relabelled(self):
        self.source.write_text('# later edit\n')
        self.export()
        report = json.loads((self.output / 'audit.json').read_text())
        self.assertFalse(report['source_files_at_export']['evaluation/source.py']['matches'])

    def test_shards_preserve_all_rows(self):
        rows = [dict(index=i, cache_lengths_by_step=[1] * 400000) for i in range(2)]
        files = audit.telemetry_shards('config', rows)
        self.assertEqual(len(files), 2)
        recovered = [json.loads(line) for value in files.values() for line in value.splitlines()]
        self.assertEqual(recovered, rows)

    def test_annotation_hashes_survive_without_absolute_paths(self):
        identity = {'question_assets_sha256': {'/private/account/questions.parquet': 'd' * 64}}
        curated = audit.curate(identity)
        self.assertNotIn('/private/account', json.dumps(curated))
        self.assertEqual(list(curated['question_assets_sha256'].values()), ['d' * 64])

    def test_pair_population_mismatch_fails(self):
        done = self.rows[1]['result']
        done['sample_identity'] = 'e' * 64
        self.write(self.attempt / 'validated.json', {k: v for k, v in done.items() if k not in ('sha256', 'attempt')})
        self.refresh()
        with self.assertRaisesRegex(ValueError, 'different populations'):
            self.export()

    def test_progress_timing_retained_without_host_or_log_messages(self):
        events = [dict(stage='request_complete', completed=1, request_seconds=2.5,
                       time_utc='2026-12-10T00:00:01Z', elapsed_seconds=4.,
                       message='PRIVATE_LOG_MESSAGE', host='PRIVATE_HOST'),
                  dict(stage='worker_complete', elapsed_seconds=5., warnings=2, errors=0)]
        (self.attempt / 'events.jsonl').write_text(''.join(json.dumps(e) + '\n' for e in events))
        self.refresh()
        self.export()
        text = (self.output / 'qat_w8/mmstar/fastv_r050/progress_summary.json').read_text()
        self.assertNotIn('PRIVATE_', text)
        result = json.loads(text)
        self.assertEqual(result['worker_elapsed_seconds'], 5.)
        self.assertEqual(result['requests'][0]['request_seconds'], 2.5)
        self.assertTrue(result['request_coverage_complete'])
        self.assertEqual(result['warnings'], 2)

    def run_cli(self, *args):
        with patch.object(audit, 'ROOT', self.repo), contextlib.redirect_stdout(io.StringIO()) as output:
            audit.main([str(arg) for arg in args])
        return output.getvalue()

    def test_folder_only_cli_finds_gate_names_bundle_and_verifies(self):
        first = self.run_cli(self.run)
        second = self.run_cli(self.run.parent)
        bundles = sorted((self.repo / 'reports/run_audits').iterdir())
        self.assertEqual(len(bundles), 2)
        self.assertNotEqual(bundles[0].name, bundles[1].name)
        for bundle in bundles:
            self.assertTrue(bundle.name.startswith('paired_smoke_1_'))
            self.assertGreater(audit.verify(bundle), 0)
            gate = json.loads((bundle / 'gate.json').read_text())
            self.assertEqual(gate['contract'], 'test_contract')
        self.assertIn('Exported and verified', first)
        self.assertIn('Exported and verified', second)

    def test_parent_with_multiple_matrices_is_not_guessed(self):
        self.write(self.run.parent / 'full/protocol.json', self.protocol)
        self.write(self.run.parent / 'full/comparison.json', dict(rows=self.rows))
        with self.assertRaisesRegex(ValueError, 'Multiple run matrices'):
            audit.resolve_run_folder(self.run.parent)

    def test_gate_discovery_uses_exact_hash_ignoring_other_reports(self):
        self.write(self.repo / 'outputs/aaa_latest_gate/report.json',
                   dict(status='passed', contract='unrelated_contract'))
        self.assertEqual(audit.find_gate(self.run, audit.sha(self.gate)), self.gate)

    def test_pilot_folder_and_frozen_subset_binding(self):
        renamed = self.run.parent / 'pilot_32'
        self.run.rename(renamed)
        self.run = renamed
        self.assertEqual(audit.resolve_run_folder(self.run.parent), renamed)
        pilot = dict(suites=dict(mmstar=dict(count=1, sample_identity='a' * 64,
                     source_identity='c' * 64, indices=[17])))
        self.protocol['policy']['image_pilot'] = pilot
        self.write(self.run / 'protocol.json', self.protocol)
        for row in self.rows:
            done = row['result']
            config = self.run / 'qat_w8/mmstar' / f'{row["method"]}_r{round(row["retention"] * 100):03d}'
            attempt = config / done['attempt']
            job = json.loads((attempt / 'job.json').read_text())
            job['policy'] = self.protocol['policy']
            self.write(attempt / 'job.json', job)
            done['sha256']['job.json'] = audit.sha(attempt / 'job.json')
            self.write(config / 'COMPLETE.json', done)
        self.write(self.run / 'comparison.json', dict(rows=self.rows))
        self.export()
        saved = json.loads((self.output / 'protocol.json').read_text())
        self.assertEqual(saved['policy']['image_pilot'], pilot)
        pilot['suites']['mmstar']['sample_identity'] = 'f' * 64
        self.write(self.run / 'protocol.json', self.protocol)
        with self.assertRaisesRegex(ValueError, 'frozen subset'):
            audit.export(self.run, self.output.parent / 'mismatch', self.gate, self.repo)

    def test_gate_discovery_missing_match_requires_explicit_override(self):
        external = self.repo / 'external/gate.json'
        external.parent.mkdir()
        self.gate.rename(external)
        with self.assertRaisesRegex(ValueError, 'No gate matching.*--gate'):
            audit.find_gate(self.run, self.protocol['policy']['w8_gate_sha256'])
        self.run_cli(self.run.parent, '--gate', external, '--name', 'external_gate')
        self.assertGreater(audit.verify(self.repo / 'reports/run_audits/external_gate'), 0)

    def test_legacy_explicit_command_still_works(self):
        self.run_cli('export', '--run', self.run, '--gate', self.gate, '--name', 'legacy')
        self.assertGreater(audit.verify(self.repo / 'reports/run_audits/legacy'), 0)

    def test_folder_only_without_gate_reference_needs_no_gate(self):
        self.protocol['policy'].pop('w8_gate_sha256')
        self.write(self.run / 'protocol.json', self.protocol)
        for row in self.rows:
            done = row['result']
            config = self.run / 'qat_w8/mmstar' / f'{row["method"]}_r{round(row["retention"] * 100):03d}'
            attempt = config / done['attempt']
            job = json.loads((attempt / 'job.json').read_text())
            job['policy'] = self.protocol['policy']
            self.write(attempt / 'job.json', job)
            done['sha256']['job.json'] = audit.sha(attempt / 'job.json')
            self.write(config / 'COMPLETE.json', done)
        self.write(self.run / 'comparison.json', dict(rows=self.rows))
        self.run_cli(self.run)
        bundle = next((self.repo / 'reports/run_audits').iterdir())
        self.assertFalse((bundle / 'gate.json').exists())
        self.assertGreater(audit.verify(bundle), 0)


if __name__ == '__main__':
    unittest.main()
