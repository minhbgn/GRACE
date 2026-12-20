"""CPU fixtures for the 25-cell r010 diagnostic. No model assets or inference."""
from contextlib import ExitStack
import fcntl
import gzip
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from evaluation.audits import snapshot_video_r010 as snap
from evaluation.protocols import postquant_images as p, postquant_videos as v
from evaluation.runners.run_lmms_matrix import pin
from evaluation.workers.postquant_images import append_record


class DiagnosticTests(unittest.TestCase):
    def setUp(self):
        stack = ExitStack()
        self.addCleanup(stack.close)
        base = Path(stack.enter_context(tempfile.TemporaryDirectory()))
        self.root = base/'outputs'/snap.reuse.NEW/'full'
        self.parent = base/'reports/run_audits'
        self.parent.mkdir(parents=True)
        self.root.mkdir(parents=True)
        (self.root/'.matrix.lock').touch()
        for key, val in dict(ROOT=base, EXP=base, STATIC=base/'static', SMOKE=base/'smoke',
                             ORIGINAL=base/'original', COUNTS={}).items():
            stack.enter_context(patch.object(p, key, val))
        stack.enter_context(patch.dict(p.RECEIPTS, {p.STATIC:p.digest(1), p.SMOKE:p.digest(2)}))
        screen = dict(videommmu_50=True, videos={}, video_prompt_hashes={})
        preflight = {}
        for suite, n in v.COUNTS.items():
            n = 50 if suite in v.REDRAW else n
            screen['videos'][suite] = dict(selected=list(range(n)), population_count=n, subset_identity=p.digest(suite))
            screen['video_prompt_hashes'][suite] = []
            preflight[suite] = dict(requests=n, sample_identity=p.digest(n))
            pin(p.STATIC/p.cell(suite,'baseline')/'completion.json',
                dict(metric='accuracy', count=n, sample_identity=p.digest(n)))
        stack.enter_context(patch.object(p,'review',return_value=(None, {}, {})))
        stack.enter_context(patch.object(v,'screen',return_value=screen))
        stack.enter_context(patch.object(v,'sources',return_value={}))
        stack.enter_context(patch.object(v,'validate_gate'))
        stack.enter_context(patch.object(v,'job_controls',side_effect=lambda job: job['video_manifest']['selected']))
        stack.enter_context(patch.object(v,'validate_job_trace'))
        stack.enter_context(patch.object(snap.joint,'historical_joint',return_value=base))
        pin(base/'manifest.json', {})
        for folder, name in [('w8','gate.json'), ('features','feature_reduction_gate.json')]:
            pin(p.ORIGINAL/folder/'report.json', dict(status='passed'))
            pin(p.SMOKE/name, dict(status='passed'))
        pin(self.root.parent/'video_gate/report.json', {})
        policy = dict(w8_gate_sha256=p.audit.sha(p.ORIGINAL/'w8/report.json'),
                      historical_feature_gate_sha256=p.audit.sha(p.ORIGINAL/'features/report.json'))
        self.frozen = dict(screen, kind=p.FOLLOWUP_CONTRACT, video_only=True, retention=.1, code={}, video_code={},
                           video_preflight=preflight, policy=policy, controls_manifest_sha256=p.RECEIPTS[p.STATIC],
                           smoke_manifest_sha256=p.RECEIPTS[p.SMOKE], bf16_identity={},
                           video_gate_sha256=p.audit.sha(self.root.parent/'video_gate/report.json'),
                           model_identity={'qat_quantized_weights.bin':p.digest(0)},
                           model_paths={'qat_w8':'/private','released_bf16':'/private'})
        for name in ['released_bf16/model_provenance.json','qat_w8/model_provenance.json','datasets/image_assets.json']:
            pin(self.root/name, dict(files_sha256={}, prompt='secret'))
        for suite, method in p.cells(self.frozen):
            if method != 'dynamic_fastv':
                (self.root/p.cell(suite,method,self.frozen)).mkdir(parents=True)
        self.first = self.root/p.cell(*p.cells(self.frozen)[0], self.frozen)

    def populate(self, with_import=False):
        f = self.frozen
        if with_import:
            source = p.digest('original')
            cells = {}
            for s, m in p.cells(f):
                cells.setdefault(s, {})[m] = dict(count=0)
            s, m = p.cells(f)[0]
            folder = self.root.parent/'reuse'
            journal = folder/snap.reuse.snapshot_file(s,m)
            journal.parent.mkdir(parents=True)
            with journal.open('xb') as stream:
                append_record(stream, [source,s,m], *self.record(0, True))
            cells[s][m] = dict(count=1, sha256=p.audit.sha(journal))
            f['video_reuse'] = dict(source_protocol_sha256=source, cells=cells, count=1,
                importer_sha256=p.audit.sha(Path(snap.reuse.__file__)), source_maps=snap.reuse.OLD_MAPS,
                target_identity=p.digest({k:x for k,x in f.items() if k != 'video_gate_sha256'}))
            pin(folder/'receipt.json', f['video_reuse'])
        pin(self.root/'protocol.json', f)
        for suite, method in p.cells(f):
            if method == 'dynamic_fastv':
                continue
            folder = self.root/p.cell(suite,method,f)
            attempt = folder/'attempt_0'
            model, ratio, runtime = p.arm(f, method)
            manifest = f['videos'][suite]
            n = len(manifest['selected'])
            binding = [p.digest(f),suite,method]
            pin(attempt/'job.json', dict(model=model, model_path='/private', retention=ratio, w8_runtime=runtime,
                suite=suite, method=method, policy=f['policy'], protocol_identity=binding[0], video_manifest=manifest,
                video_prompt_hashes=[]))
            pin(attempt/'runtime.json', dict(runtime='BF16',converted_modules=0,fused_calls=0) if not runtime else
                dict(converted_modules=196,exact_export_reconstruction=True,sidecar_sha256=p.digest(0)))
            pin(attempt/'exit.json', dict(returncode=0))
            for name in ('results.json','samples.jsonl','dataset.json'):
                (attempt/name).write_text('secret')
            reused = with_import and folder == self.first
            with (attempt/'private.jsonl').open('xb') as journal, (attempt/'telemetry.jsonl').open('x') as traces, \
                    (attempt/'scoring_numeric.jsonl').open('x') as scores:
                for i in range(n):
                    row, trace = self.record(i, reused and i == 0)
                    point = {k:trace[k] for k in ('index','source_index','question_identity','expansion_weight')}
                    append_record(journal,binding,row,trace)
                    print(json.dumps(trace),file=traces)
                    print(json.dumps(dict(point,correct=1)),file=scores)
            done = dict(metric='accuracy', count=n, sample_identity=p.digest(n), score_percent=100,
                        population_estimates=dict(subset_identity=p.digest(suite),weighted_estimated_accuracy_percent=100))
            if reused:
                done['imported_rows'] = 1
            pin(attempt/'validated.json',done)
            pin(folder/'COMPLETE.json', dict(done,attempt=attempt.name,
                sha256={path.name:p.audit.sha(path) for path in attempt.iterdir()}))

    def record(self, i, reused):
        sampling = dict(adaptation={})
        trace = dict(index=i, source_index=i, question_identity=p.digest(i), expansion_weight=1,
                     generated_token_ids=[123], model_seconds=1, sampling_identity=p.digest(sampling),
                     baseline_sampling_identity=v.sampling(sampling), fixed_output_profile_records=[])
        if reused:
            trace['reused_from_index'] = 7
        return dict(sampling=sampling,generation=dict(token_ids=[123]),answer='secret'), trace

    def test_verified_import(self):
        self.populate(with_import=True)
        rows = p.read(snap.snapshot()/'comparison.json')['rows']
        self.assertEqual(sum(r['imported_rows'] for r in rows), 1)
        self.assertEqual(sum(r['new_scored_generations'] for r in rows), 4249)
        next((self.root.parent/'reuse').rglob('private.jsonl')).write_text('changed')
        with self.assertRaisesRegex(ValueError,'hash mismatch'):
            snap.snapshot()

    def test_interim_and_integrity(self):
        self.populate()
        before = p.audit.sha(self.root/'protocol.json')
        bundle = snap.snapshot()
        self.assertEqual(before, p.audit.sha(self.root/'protocol.json'))
        p.audit.verify(bundle)
        self.assertTrue(bundle.name.startswith('INTERIM_'))
        report = p.read(bundle/'comparison.json')
        self.assertFalse(report['final_audit'])
        self.assertEqual((len(report['rows']), report['scored_requests']), (25,4250))
        self.assertEqual({x['suite'] for x in report['deferred']}, set(v.COUNTS))
        self.assertTrue(all(x['method']=='dynamic_fastv' and 'result' not in x for x in report['deferred']))
        self.assertNotIn('model_paths',p.read(bundle/'protocol.json'))
        self.assertIn('dynamic_fastv',p.read(bundle/'protocol.json')['policy']['methods'])
        self.assertFalse(list(bundle.rglob('private.jsonl')))
        self.assertEqual(len(list(bundle.rglob('completion.json'))),25)
        lines = []
        for path in bundle.rglob('*.gz'):
            with gzip.open(path) as stream:
                lines.extend(stream.readlines())
        self.assertEqual(len(lines),4250)
        self.assertNotIn(b'generated_token_ids', b''.join(lines))
        self.assertNotIn(b'secret', b''.join(path.read_bytes() for path in bundle.rglob('*.json')))
        (bundle/'comparison.json').write_text('{}')
        with self.assertRaisesRegex(ValueError,'integrity'):
            p.audit.verify(bundle)
        (self.first/'attempt_0/results.json').write_text('changed')
        with self.assertRaisesRegex(ValueError,'hash mismatch'):
            snap.snapshot()
        self.assertEqual(list(self.parent.iterdir()), [bundle])

    def test_incomplete_busy_wrong_scope_and_started_dynamic(self):
        pin(self.root/'protocol.json', self.frozen)
        with self.assertRaisesRegex(ValueError,'Incomplete'):
            snap.snapshot()
        with (self.root/'.matrix.lock').open('rb') as lock:
            fcntl.flock(lock,fcntl.LOCK_EX)
            with self.assertRaises(BlockingIOError):
                snap.snapshot()
        for field in [dict(video_only=False),dict(videommmu_50=False),dict(retention=.5)]:
            with self.assertRaisesRegex(ValueError,'Expected'):
                snap.scope(self.root,dict(self.frozen,**field))
        for s,m in p.cells(self.frozen):
            folder = self.root/p.cell(s,m,self.frozen)
            if m != 'dynamic_fastv':
                (folder/'COMPLETE.json').touch()
        dynamic = self.root/p.cell('videomme','dynamic_fastv',self.frozen)
        (dynamic/'attempt_0').mkdir(parents=True)
        with self.assertRaisesRegex(ValueError,'already started'):
            snap.snapshot()
        self.assertFalse(list(self.parent.iterdir()))
