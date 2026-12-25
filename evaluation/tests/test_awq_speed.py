"""Offline EXP-023B / 024B tests. All performance measurements here are invented fixtures."""
from contextlib import redirect_stdout
from io import StringIO
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import warnings

import torch

from evaluation.protocols import postquant_images as p, video_trial as t
from experiments.awq_speed import study as s, worker, evidence, run
from qwenvl.quantize import convert_to_awq

H = 'a'*64
LIMIT = 36*t.GIB


class ReleaseCache(unittest.TestCase):
    def test_snapshot_checks_lfs_hash_with_and_without_shared_xet_store(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            snapshot = root/'repo'/'snapshots'/s.REV/'model.safetensors'
            snapshot.parent.mkdir(parents=True)
            shared = root/'blobs'/'aa'/H
            shared.parent.mkdir(parents=True)
            shared.write_bytes(b'packed weights')
            digest = p.audit.sha(shared)
            blob = root/'repo'/'blobs'/digest
            blob.parent.mkdir()
            blob.write_bytes(shared.read_bytes())
            snapshot.symlink_to(Path('../../blobs')/digest)
            worker.verify_lfs_blob(snapshot, p.audit.sha(snapshot))
            blob.unlink()
            blob.symlink_to(Path('../../blobs/aa')/H)
            self.assertEqual(snapshot.resolve(), shared)
            worker.verify_lfs_blob(snapshot, p.audit.sha(snapshot))
            shared.write_bytes(b'altered weights')
            with self.assertRaisesRegex(ValueError, 'HF LFS digest mismatch'):
                worker.verify_lfs_blob(snapshot, p.audit.sha(snapshot))


class Packing(unittest.TestCase):
    @unittest.skipUnless(os.environ.get('TRITON_INTERPRET') == '1', 'Requires the optional CPU interpreter')
    def test_interpreted_triton_reads_author_words(self):
        from qwenvl.quantize import pack_qat_linear
        from evaluation.protocols.int4_gemm import _packed_gemm
        n, k = 64, 256
        scales = torch.tensor([.125, .25]).repeat(n, 1)
        w = ((torch.arange(n)[:, None]+torch.arange(k))%16-8)*scales.repeat_interleave(128, dim=1)
        packed = pack_qat_linear(w, scales.log(), None, 4, 128)
        for m in s.ROWS:
            x = (torch.arange(m*k).reshape(m, k)%7-3).half()
            y = torch.empty(m, n, dtype=torch.float16)
            _packed_gemm[((m+31)//32, 1)](x, packed.qweight, packed.qzeros, packed.scales,
                                           y, m, n, k, 128, 32, 64, 32, num_warps=4)
            torch.testing.assert_close(y, (x.float() @ w.T).half(), rtol=0, atol=0)

    def test_official_converter_vs_actual_local_packer_and_cache(self):
        class Tiny(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.proj = torch.nn.Linear(256, 32, bias=False)
                self.config = SimpleNamespace(qat={'num_replaced': 1})

            @classmethod
            def from_pretrained(cls, *args, **kwargs):
                return cls()

            def to(self, device):
                return self  # stub the final GPU transfer only

        scales = torch.tensor([.125, .25]).repeat(32, 1)
        codes = (torch.arange(32)[:, None]+torch.arange(256))%16-8
        w = codes*scales.repeat_interleave(128, dim=1)
        with TemporaryDirectory() as tmp, patch.dict(sys.modules, {
                'transformers': SimpleNamespace(Qwen3VLForConditionalGeneration=Tiny),
                'evaluation.protocols.int4_gemm': SimpleNamespace(int4_matmul=None)}):
            path = Path(tmp)/'qat_quantized_weights.bin'
            torch.save({'proj.weight': w, 'proj.log_scale': scales.log().flatten()}, path)
            ref = Tiny()
            self.assertEqual(convert_to_awq(ref, str(path), verbose=False), ['proj'])
            for _ in range(2):
                model, audit = worker.load_model(tmp, True, 'sdpa', Path(tmp)/'cache', p.audit.sha(path))
                self.assertTrue(audit['integer_codes_verified'])
                m = model.proj
                for name in ('qweight', 'qzeros', 'scales'):
                    self.assertTrue(torch.equal(getattr(ref.proj, name), getattr(m, name)))
                self.assertTrue((m.qzeros == -2004318072).all())
                self.assertEqual(m.qweight[0, 0].item(), 0x75316420)
                self.assertTrue(torch.equal(m.scales, scales.T.half()))
                restored = worker.awq.dequantize_gemm(m.qweight, m.qzeros, m.scales, 4, 128)
                self.assertTrue(torch.equal(restored, w.T.half()))

    def test_no_silent_fallback_and_restoration(self):
        awq = worker.awq
        naive = awq.WQLinear_GEMM._naive
        with patch.object(awq, '_AWQ_EXT_OK', False), self.assertRaises(ValueError):
            with worker.fused_only({}):
                pass
        audit = dict(fused_calls=0)
        ext = SimpleNamespace(gemm_forward_cuda=lambda x: 7)
        with patch.object(awq, '_AWQ_EXT_OK', True), patch.object(awq, 'awq_ext', ext), warnings.catch_warnings():
            warnings.simplefilter('ignore')
            with self.assertRaisesRegex(RuntimeError, 'fallback'), worker.fused_only(audit):
                self.assertEqual(awq.awq_ext.gemm_forward_cuda(SimpleNamespace(is_cuda=True, shape=(1, 128))), 7)
                awq.WQLinear_GEMM(4, 128, 128, 32, False, 'cpu')(torch.zeros(1, 128))
            self.assertIs(awq.awq_ext, ext)
            self.assertIs(awq.WQLinear_GEMM._naive, naive)
            self.assertEqual(audit['fused_calls'], 1)

    def test_window(self):
        trial = worker.Study(None, {'policy': {'feature_reduction': {}}}, {}, LIMIT)
        trial.pipeline = worker.video.resolve()
        trial.arm = 'release_cuda'
        name = s.CASES[0]
        case = s.a.controls()[name]
        model = SimpleNamespace(lm_head=torch.nn.Identity())
        audit = dict(fused_calls=0)
        proc = SimpleNamespace(tokenizer=SimpleNamespace(eos_token_id=5, decode=lambda *a, **kw: None))
        trial.worker = model, audit, proc, None
        trial.build = lambda *a: (SimpleNamespace(to=lambda _: None), {}, {'total': .01}, None)

        def generate(*args, **kwargs):
            model.lm_head(torch.ones(1, 1, 8))
            audit['fused_calls'] += 784
            return torch.tensor([[4, 5]]), dict(trace_identity=H, input_text_tokens=case['input_text_tokens'],
                input_visual_tokens=case['original_input_visual_tokens'], final_kv_bytes=1,
                vision_and_embedding_seconds=.1, prefill_seconds=.1, decode_seconds=.1, model_seconds=.31)

        with patch.object(worker.video, '_generate', generate), patch.object(torch.cuda, 'synchronize'), \
                patch.object(torch.cuda, 'reset_peak_memory_stats'), \
                patch.object(torch.cuda, 'max_memory_allocated', return_value=10), \
                patch.object(torch.cuda, 'max_memory_reserved', return_value=11):
            self.assertEqual(trial.window([name], None)['rows'][0]['calls'], 784)
            trial.arm = 'bf16'
            with self.assertRaisesRegex(ValueError, 'Dispatch'):
                trial.window([name], None)


def stages(plan, seconds=8):
    results = []
    for i, arms in enumerate(plan['rounds']):
        for arm in arms:
            bf = arm == 'bf16'
            micro = [dict(shape=s.key(shape), m=m, ms=[.05]*7, relative_l2=.001)
                     for shape in s.SHAPES for m in s.ROWS]
            data = dict(packed=None if bf else H, micro=[] if bf else micro, inputs=dict.fromkeys(s.CASES, H))
            for mode, steps in [('fixed32', 32), ('natural', 2)]:
                data[mode] = []
                for names in s.BLOCKS:
                    rows = [dict(case=n, tokens=steps, calls=s.calls(arm, n, steps), trace=H,
                             kv=(s.old.prompt(n)+steps-1)*28*4096, peak=(14 if bf else 12)*t.GIB,
                             reserved=15*t.GIB, vision=.1, prefill=.1, decode=.1, model=.31, wait=.1, cpu=.1)
                            for n in names]
                    data[mode].append(dict(seconds=seconds if arm == 'release_cuda' else 10, rows=rows))
            results.append(dict(stage=f'{i+1}-{arm}', elapsed=60., data=data))
    return results


class Replay(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.plan = s.plan('fused')

    def test_targets(self):
        for seconds, action, target in [(11, 'continue_EXP025', False), (10, 'review_W4_runtime', False),
                                        (8, 'review_W4_runtime', True)]:
            d = s.replay(self.plan, stages(self.plan, seconds), LIMIT, False)
            self.assertEqual(d['action'], action)
            self.assertEqual(d['comparisons']['release_cuda']['target'], target)
        rows = stages(self.plan)
        rows[3]['data']['natural'][0]['rows'][0]['peak'] = 14*t.GIB
        self.assertFalse(s.replay(self.plan, rows, LIMIT, False)['comparisons']['release_cuda']['target'])

    def test_triton_has_no_fused_conclusion(self):
        plan = s.plan('triton')
        self.assertEqual(s.replay(plan, stages(plan), LIMIT, False)['action'], 'fused_unmeasured')

    def test_split_or_length_confound(self):
        for change in ('fixed32', 'natural', 'length', 'repeat'):
            records = stages(self.plan)
            data = records[4]['data']
            if change == 'repeat':
                data['natural'][0]['rows'][0]['trace'] = 'b'*64
            elif change == 'length':
                row = data['natural'][0]['rows'][0]
                row.update(tokens=1, calls=row['calls']-196, kv=row['kv']-28*4096)
            else:
                data[change][0]['seconds'] = 20
            self.assertEqual(s.replay(self.plan, records, LIMIT, False)['action'], 'inconclusive')

    def test_reject_drift(self):
        for mutate in (lambda d: d.update(packed='c'*64), lambda d: d['inputs'].update({'tempcompass-0': 'c'*64}),
                       lambda d: d['micro'][0].update(relative_l2=.2), lambda d: d['micro'][0].update(ms=[0]*7),
                       lambda d: d['natural'][0]['rows'][0].update(calls=0), lambda d: d['fixed32'].pop()):
            records = stages(self.plan)
            mutate(records[3]['data'])
            with self.assertRaises(ValueError):
                s.replay(self.plan, records, LIMIT, False)
        with self.assertRaises(ValueError):
            run.attempt('../unsafe')

    def test_export_verify_and_incomplete(self):
        records = stages(self.plan)
        for seq in (records, records[:3], []):
            failed = seq != records
            if failed:
                with self.assertRaises(ValueError):
                    s.replay(self.plan, seq, LIMIT, False)
            with TemporaryDirectory() as tmp, redirect_stdout(StringIO()):
                root = Path(tmp)/'simulated'
                root.mkdir()
                files = {}
                for i, record in enumerate(seq):
                    path = root/f'stage-{i:02}.json'
                    t.write(path, record)
                    files[path.name] = evidence.inventory(path)
                device = dict(total=40*t.GIB, limit=LIMIT, gpu_uuid_hash=H,
                    environment=p.read(p.SMOKE/'gate.json')['environment'],
                    packages=p.read(p.SMOKE/'protocol.json')['environment']['packages'],
                    identities=dict(self.plan['identities'], preflight=H, policy=H, videos=H),
                    assets=dict(local=dict.fromkeys(['model.safetensors', 'config.json', 'run_summary.json',
                            'launch_recipe.json', 'qat_quantized_weights.bin'], H),
                        release=dict.fromkeys(['model.safetensors', 'config.json', 'awq_quantized_modules.json'], H),
                        extension=dict(version='test', sha256=H)))
                state = dict(plan=self.plan, files=files, device=device if seq else None,
                    decision=s.replay(self.plan, seq, LIMIT, failed), failure='timeout' if failed else None,
                    exit=dict(host_peak=1, device_peak_sampled=1, compute_samples=1, status=0, elapsed=30.),
                    run=dict(gpu=2, minutes=90, checkouts={k:dict(source_commit='a'*40, dirty=False)
                         for k in ('Distillation', 'LLMC', 'GRACE')}))
                t.write(root/'result.json', state)
                with patch.object(p, 'ROOT', Path(tmp)), patch.object(s, 'plan', return_value=self.plan):
                    folder = evidence.export(root)
                    self.assertEqual(evidence.verify(folder), state)
                    (folder/'summary.md').write_text('altered')
                    with self.assertRaisesRegex(ValueError, 'Report drift'):
                        evidence.verify(folder)
