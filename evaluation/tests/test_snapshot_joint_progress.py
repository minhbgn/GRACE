"""CPU-only fixtures for the stand-alone interim diagnostic."""
from contextlib import ExitStack
import fcntl
import gzip
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from evaluation.audits import snapshot_joint_progress as snap
from evaluation.protocols import postquant_images as p, postquant_videos as v
from evaluation.runners.run_lmms_matrix import pin
from evaluation.workers.postquant_images import append_record


class SnapshotTests(unittest.TestCase):
    def setUp(self):
        stack = ExitStack()
        self.addCleanup(stack.close)
        self.base = Path(stack.enter_context(tempfile.TemporaryDirectory()))
        self.old, self.new = [self.base/f'outputs/postquant_joint_00{i}/full' for i in (2,3)]
        self.suite, self.method = 'tempcompass','sparsevlm'
        self.folder = self.new/p.cell(self.suite,self.method)
        self.old_folder = self.old/p.cell(self.suite,self.method)
        self.static = self.base/'static'
        stack.enter_context(patch.dict(p.RECEIPTS,{self.static:p.digest(123)}))
        (self.base/'reports/run_audits').mkdir(parents=True)
        self.controls = [dict(index=i,source_index=i,question_identity=p.digest(i),expansion_weight=1,
                              baseline_sampling_identity=v.sampling(dict(adaptation={}))) for i in range(4)]
        for obj,key,value in [(p,'ROOT',self.base),(p,'EXP',self.base),(p,'STATIC',self.static),
                              (p,'COUNTS',{}),(p,'CELLS',[]),(p,'METHODS',('dart',self.method)),
                              (v,'COUNTS',{self.suite:4})]:
            stack.enter_context(patch.object(obj,key,value))
        for obj,key in [(v,'review'),(v,'validate_gate'),(v,'validate_trace'),(snap.recovery,'compatible')]:
            stack.enter_context(patch.object(obj,key))
        stack.enter_context(patch.object(v,'controls',return_value=iter(self.controls)))
        stack.enter_context(patch.object(v,'sources',return_value={}))
        old = dict(videos={self.suite:{}},video_code={},code={})
        pin(self.old.parent/'video_gate/report.json',{})
        old['video_gate_sha256'] = p.audit.sha(self.old.parent/'video_gate/report.json')
        pin(self.old/'protocol.json',old)
        self.before = self.add(self.old_folder,old,0)
        prior = dict(protocol_identity=p.digest(old),complete=False,count=1,
                     journals={'attempt_0':p.audit.sha(self.before)})
        done = dict(count=4,metric='accuracy',score_percent=75,sample_identity=p.digest(1),
                    telemetry=dict(model_seconds=dict(total=4)))
        self.completed = self.old/p.cell(self.suite,'dart')
        pin(self.completed/'COMPLETE.json',done)
        frozen = dict(old,controls_manifest_sha256=p.RECEIPTS[self.static],smoke_manifest_sha256=p.RECEIPTS[p.SMOKE],
            recovery=dict(protocol_identity=p.digest(old),cells={str(p.cell(self.suite,self.method)):prior,
                str(p.cell(self.suite,'dart')):dict(complete=True,count=4,
                    completion_sha256=p.audit.sha(self.completed/'COMPLETE.json'))}))
        pin(self.new.parent/'video_gate/report.json',{})
        pin(self.new/'protocol.json',frozen)
        self.frozen = frozen
        self.active = self.add(self.folder,frozen,1)
        pin(self.new/'datasets/image_assets.json',{})
        pin(self.new/'qat_w8/model_provenance.json',{})
        for method in ('baseline','fastv'):
            pin(self.static/p.cell(self.suite,method)/'completion.json',done)
        stack.enter_context(patch.object(p,'review',return_value=(None,old,{})))
        stack.enter_context(patch.object(snap.recovery,'inventory',return_value=frozen['recovery']))
        def completion(root,protocol,suite,method,tracker):
            self.assertEqual((root,method),(self.old,'dart'))
            return dict(tracker.read(p.cell(suite,method)/'COMPLETE.json'),attempt='attempt_0')
        stack.enter_context(patch.object(p,'completion',completion))
        for name in ('job','runtime','validated','exit'):
            pin(self.completed/'attempt_0'/f'{name}.json',dict(raw='do not export',prompt='do not export'))
        stack.enter_context(patch.object(snap,'complete_rows',return_value=iter(self.controls)))

    def add(self,folder,frozen,i):
        path = folder/f'attempt_{i}'/'private.jsonl'
        path.parent.mkdir(parents=True)
        with path.open('xb') as stream:
            append_record(stream,[p.digest(frozen),self.suite,self.method],
                          dict(raw='private answer',generation=dict(token_ids=[2]),sampling=dict(adaptation={})),
                          dict(self.controls[i],generated_token_ids=[2],sampling_identity=p.digest(dict(adaptation={})),
                               model_seconds=1))
        return path

    def test_live_prefix_and_transfer(self):
        with self.active.open('ab') as stream:
            stream.write(b'torn')
        with (self.new/'.matrix.lock').open('w') as lock:
            fcntl.flock(lock,fcntl.LOCK_EX | fcntl.LOCK_NB)
            bundle = snap.snapshot()
        p.audit.verify(bundle)
        result = p.read(bundle/'comparison.json')
        self.assertEqual((result['scored'],result['saved'],result['expected']),(12,14,16))
        self.assertEqual(result['completed_cells'],3)
        self.assertEqual(result['rows'][-1]['status'],'unscored')
        self.assertIsNone(result['rows'][-1]['score_pct'])
        self.assertIsNone(result['rows'][-1]['speedup_vs_r100'])
        with gzip.open(bundle/p.cell(self.suite,self.method)/'unscored-000.jsonl.gz') as stream:
            lines = stream.read()
        self.assertEqual([json.loads(line)['index'] for line in lines.splitlines()],[0,1])
        self.assertNotIn(b'generated_token_ids',lines)
        self.assertNotIn(b'private answer',lines)
        self.assertTrue(self.active.read_bytes().endswith(b'torn'))
        self.assertFalse(list(bundle.rglob('private.jsonl')))
        (bundle/'comparison.csv').write_text('changed')
        with self.assertRaisesRegex(ValueError,'integrity'):
            p.audit.verify(bundle)

    def test_new_record_after_cut_excluded_and_summary_only(self):
        real = snap.capture
        def grow(folder):
            cuts = real(folder)
            self.add(self.folder,self.frozen,2)
            return cuts
        with patch.object(snap,'capture',grow):
            bundle = snap.snapshot(True)
        self.assertEqual(p.read(bundle/'comparison.json')['saved'],14)
        self.assertFalse(list(bundle.rglob('*.gz')))

    def test_bad_checksum_does_not_publish(self):
        self.active.write_bytes(b'wrong '+self.active.read_bytes())
        with self.assertRaisesRegex(ValueError,'hash mismatch'):
            snap.snapshot()
        self.assertFalse(list((self.base/'reports/run_audits').iterdir()))
