"""Offline W4 handoff checks. No server artifacts, model imports or GPU required."""
import gzip
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from evaluation.audits import export_w4_audit as w4

audit = w4.audit


class W4AuditTest(unittest.TestCase):
    def test_published_inventory(self):
        full, timing = w4.inventory(audit.Evidence(audit.ROOT))
        self.assertEqual(len(full['jobs']), 120)
        self.assertEqual(len(timing['rows']), 10)
        self.assertEqual(len({r['marker'] for r in full['jobs']}), 120)
        self.assertEqual(len({r['marker'].split('/')[1] for r in full['jobs']}), 3)

    def setUp(self):
        sandbox = tempfile.TemporaryDirectory()
        self.addCleanup(sandbox.cleanup)
        self.repo = Path(sandbox.name)
        self.root = w4.EXP / 'outputs/original/full'
        self.out = self.repo / 'reports/run_audits'
        self.policy = dict(seed=42)
        self.original = self.put(self.root / 'protocol.json', dict(policy=self.policy))
        self.subset = self.put(w4.TIMING / 'subset.json', dict(samples=[
            dict(id=f'PRIVATE-{i}', video_id=i, expansion_weight=36, stratum='short_q2')
            for i in range(50)]))
        ref = self.put(w4.TIMING / 'reference/protocol.json', dict(source_protocol_sha256=self.original))
        self.protocol = self.put(w4.TIMING / 'protocol.json', dict(reference_protocol_sha256=ref,
            subset_sha256=self.subset, execution={}, policy=self.policy))
        for root, suite in [(self.root, 'ai2d'), (w4.TIMING / 'reference', 'videomme')]:
            self.put(root / 'datasets' / (suite + '.json'), dict(questions=3, gold=123456789))
            self.put(root / 'qat_w4/model_provenance.json', dict(model_path='/PRIVATE'))
        self.put(self.root / 'datasets/image_assets.json', {})

    def put(self, name, data):
        file = self.repo / name
        file.parent.mkdir(parents=True, exist_ok=True)
        if isinstance(data, list):
            file.write_text(''.join(json.dumps(row) + '\n' for row in data))
        else:
            file.write_bytes(audit.encode(data))
        return audit.sha(file)

    def cell(self, timing=False, bad_layers=False, bad_order=False):
        n = 50 if timing else 3
        suite = 'videomme' if timing else 'ai2d'
        folder = (w4.TIMING if timing else self.root / 'qat_w4' / suite) / 'baseline_r100'
        attempt = folder / 'attempt_01'
        job = dict(model='qat_w4', method='baseline', suite=suite, retention=1., limit=None,
                   policy=self.policy, subset_sha256=self.subset, execution={}, prompt='PRIVATE')
        rows = [dict(index=i, fused_int4_calls=1, input_visual_tokens=6, original_input_visual_tokens=6,
                     decoder_layer_visual_tokens=[6] * (27 if bad_layers else 28),
                     output_text_tokens=2, generated_token_ids=[123456789, 151645], model_seconds=1.,
                     fixed_output_profile_seconds=[] if timing else [2.] * 3) for i in range(n)]
        validated = dict(count=n, output_cutoffs=0, sample_identity='f'*64, score_percent=50.,
                         telemetry=dict(model_seconds=dict(total=n, mean=1., max=1.)))
        files = {'job.json': job, 'runtime.json': dict(converted_modules=196, integer_codes_verified=True),
                 'exit.json': dict(returncode=0), 'validated.json': validated,
                 'telemetry.jsonl': rows, 'samples.jsonl': [dict(answer='PRIVATE')]}
        if timing:
            files['timing.jsonl'] = [dict(index=i, id=f'PRIVATE-{i+int(bad_order)}', request_seconds=3.,
                preprocess_seconds=1., staging_seconds=1., generate_call_seconds=1.) for i in range(n)]
        else:
            self.private = self.repo / attempt / 'samples.jsonl'
        sha256 = {name: self.put(attempt / name, data) for name, data in files.items()}
        marker = folder / 'COMPLETE.json'
        digest = self.put(marker, dict(validated, attempt=attempt.name, sha256=sha256))
        row = dict(marker=str(marker.relative_to(w4.EXP)), marker_sha256=digest,
                   attempt=str(attempt.relative_to(w4.EXP)), config=folder.name)
        if timing:
            return dict(row, model=dict(full_seconds=1800.), request=dict(full_seconds=5400.))
        return dict(row, **validated, policy=self.policy, suite=suite, model_seconds_sum=3.,
                    fixed_32_seconds=2., origin='original')

    def fixture(self, bad_layers=False, bad_order=False):
        full = dict(jobs=[self.cell(bad_layers=bad_layers)], original_protocol_sha256=self.original,
                    recovery_protocol_sha256='a'*64, source_checks=[])
        timing = dict(rows=[self.cell(True, bad_order=bad_order)], subset_sha256=self.subset,
                      protocol_sha256=self.protocol)
        return patch.object(w4, 'inventory', return_value=(full, timing))

    def test_roundtrip_and_redaction(self):
        with self.fixture() as inventory:
            bundle = w4.export(self.repo, 1024**2)
            groups = w4.review(bundle, *inventory.return_value)
            self.assertEqual(groups['baseline_r100', '1-192'], [1., 1., 1.])
            inventory.return_value[0]['jobs'][0]['model_seconds_sum'] = 4.
            with self.assertRaisesRegex(ValueError, 'Model time mismatch'):
                w4.review(bundle, *inventory.return_value)
        self.assertGreater(audit.verify(bundle), 10)
        for path in bundle.rglob('*'):
            if path.is_file():
                data = gzip.decompress(path.read_bytes()) if path.suffix == '.gz' else path.read_bytes()
                for secret in (b'PRIVATE', b'123456789', b'generated_token_ids'):
                    self.assertNotIn(secret, data)
        self.assertEqual(json.loads((bundle / 'comparison.json').read_text())['jobs'][0]['config'],
                         'baseline_r100')
        shard = next((bundle / 'timing50').rglob('*.gz'))
        records = list(map(json.loads, gzip.decompress(shard.read_bytes()).splitlines()))
        self.assertEqual(len(records), 50)
        self.assertEqual(records[-1]['request_seconds'], 3.)
        self.assertEqual(records[-1]['stratum'], 2)
        shard.write_bytes(b'corrupt')
        with self.assertRaisesRegex(ValueError, 'integrity'):
            audit.verify(bundle)

    def test_private_artifact_drift(self):
        with self.fixture(), self.assertRaisesRegex(ValueError, 'hash mismatch'):
            self.private.write_text('changed')
            w4.export(self.repo, 1024**2)
        self.assertFalse(list(self.out.iterdir()))

    def test_invalid_layer_or_timing_alignment(self):
        for fault, error in [('bad_layers', 'trace'), ('bad_order', 'Timing sample')]:
            with self.fixture(**{fault: True}), self.assertRaisesRegex(ValueError, error):
                w4.export(self.repo, 1024**2)
            self.assertFalse(list(self.out.iterdir()))

    def test_size_guard(self):
        with self.fixture(), self.assertRaisesRegex(ValueError, 'Size guard'):
            w4.export(self.repo, 12)
        self.assertFalse(list(self.out.iterdir()))
