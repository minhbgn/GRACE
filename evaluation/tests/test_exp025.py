"""Synthetic only. No CUDA, weights, videos or answers."""
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
import unittest
from evaluation.tests import test_packed_w8_speed as old
from evaluation.protocols import postquant_images as p, video_trial as t
from experiments.native_ptq import study as s, evidence, run

H = old.H
LIMIT = 36*t.GIB


def screen(plan, cost=1.):
    trials = {name: [dict(config=cfg, cubin=H, signed_mma=True, exact=True, encode=[1]*7,
                          total=[2]*7, scaled_dot=[1]*7) for cfg in s.CONFIGS] for name in plan['shapes']}
    groups = {arm:[dict(rows=m, finite=True, exact=True, encodes=4 if arm=='shared' else 7,
                        ms=[cost if arm=='shared' else 2]*7) for m in [512,*plan['tails'],1]]
              for arm in ['bf16','fast','shared','independent']}
    for arm in ('bf16','fast'):
        for item in groups[arm]:
            del item['exact'],item['encodes']
    row = dict(launches={'_encode':4,'_w8a8':7}, packed_sha256=H, pack_seconds=1, modules=196, trials=trials, groups=groups)
    row['screen'] = s.screen(row,plan)
    return row


def stages(plan, cost=1.):
    records = []

    def add(stage, names, **data):
        inputs = [dict(case=n,identity=H,seconds=1.) for n in names]
        records.append(dict(stage=stage, data=dict(data,inputs=inputs), elapsed=.1))

    add('screen', plan['probes'][:1], **screen(plan,cost))
    if cost >= 2:
        return records
    for i, case in enumerate(plan['probes']):
        add('gate',[case],case=case,exact=True,trace=H,dispatch=s.expected_counts([case],[2]),
            cubins=[f'{n:064x}' for n in range(4)],reference='independent' if i else 'fp64', logit_max=[0.,0.])
    for number,order in enumerate(plan['rounds'],1):
        for arm in order:
            windows = []
            for names,fixed in s.base.schedule(plan):
                w = old.window('packed' if arm=='ptq' else arm,names,fixed)
                w.update(arm=arm, dispatch={})
                if arm=='ptq':
                    w.update(seconds=.9,dispatch=s.expected_counts(names,[r['steps'] for r in w['rows']]))
                windows.append(w)
            add('round',[n for b in s.base.BLOCKS for n in plan['init']['queues'][b]],
                arm=arm, number=number, load_seconds=2., windows=windows)
    return records


class Study(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.plan = s.plan()

    def test_contract(self):
        self.assertEqual(self.plan['init']['video_pipeline']['preset'], 'B+C2+D')
        self.assertEqual(self.plan['retention'], 1.)
        self.assertFalse(self.plan['quality_evaluated'] or self.plan['fallback'])
        self.assertEqual(self.plan['tails'],[210,209,212,338,341,331,67,279,345,416])
        self.assertEqual(sum(self.plan['shapes'].values()),196)
        self.assertEqual(len(self.plan['rounds']),2)
        names = [n for b in s.base.BLOCKS for n in self.plan['init']['queues'][b]]
        self.assertEqual(s.expected_counts(names,[2]*10),
                         dict(full=196*656, tail=1960, decode=1960, encode_full=112*656,
                              encode_tail=1120, encode_decode=1120))

    def test_stopping_rules(self):
        self.assertEqual(s.replay(stages(self.plan),self.plan,LIMIT)['outcome'],'pilot_target')
        for cost in [2,3]:
            self.assertEqual(s.replay(stages(self.plan,cost),self.plan,LIMIT)['outcome'],'screen_stop')
        row = screen(self.plan)
        row['trials']['2048x2048'] = [dict(config=c,failure='resources') for c in s.CONFIGS]
        row['groups'] = {}
        row['launches'] = {}
        self.assertEqual(s.screen(row,self.plan)['reason'],'no_valid_kernel')

    def test_memory_speed_and_length(self):
        for reason in ('memory','speed','length'):
            seq = stages(self.plan)
            w = seq[6]['data']['windows'][2]
            if reason == 'memory':
                w['rows'][0]['peak'] = 21*t.GIB
            elif reason == 'speed':
                w['seconds'] = 2.
            else:
                row = w['rows'][0]
                row.update(steps=3,packed=row['packed']+196,kv_bytes=row['kv_bytes']+28*4096)
                w['dispatch'] = s.expected_counts([row['case']],[3])
            self.assertEqual(s.replay(seq,self.plan,LIMIT)['outcome'],
                             'length_confounded' if reason == 'length' else 'reject')

    def test_invalid_receipts(self):
        for kind in ('extra','trace','source','dispatch','mma','reuse','order','cache','input','logits'):
            seq = stages(self.plan)
            d = seq[5]['data']
            if kind == 'extra':
                seq[1]['data']['answer'] = 'private'
            if kind == 'trace':
                seq[0]['data']['launches']['_encode'] = 7
            if kind == 'source':
                seq[0]['data']['packed_sha256'] = 'x'
            if kind == 'dispatch':
                d['windows'][0]['dispatch']['full'] -= 1
            if kind == 'mma':
                seq[0]['data']['trials']['2048x2048'][0]['signed_mma'] = False
            if kind == 'reuse':
                seq[0]['data']['groups']['shared'][0]['encodes'] = 7
            if kind == 'order':
                seq[4],seq[5] = seq[5],seq[4]
            if kind == 'cache':
                d['windows'][0]['rows'][0]['kv_bytes'] = 1
            if kind == 'input':
                d['inputs'][0]['identity'] = 'b'*64
            if kind == 'logits':
                seq[1]['data']['logit_max'][0] = 2
            with self.subTest(kind=kind), self.assertRaises(ValueError):
                s.replay(seq,self.plan,LIMIT)

    def test_attempt_path(self):
        with self.assertRaises(ValueError):
            run.attempt('../unsafe')

    def test_bundle(self):
        seq = stages(self.plan)
        for i in range(len(seq)):
            with self.assertRaises(ValueError):
                s.replay(seq[:i],self.plan,LIMIT)
            self.assertIsNone(s.replay(seq[:i],self.plan,LIMIT,True))
        for records in (seq, seq[:2], [], stages(self.plan,2.)):
            with TemporaryDirectory() as tmp, redirect_stdout(StringIO()):
                root = Path(tmp)/'simulated'
                root.mkdir()
                files = {}
                for i,row in enumerate(records):
                    path = root/f'stage-{i:02}.json'
                    t.write(path,row)
                    files[path.name] = evidence.inventory(path)
                device = dict(total=40*t.GIB,limit=LIMIT,gpu_uuid_hash=H,
                              environment=p.read(p.SMOKE/'gate.json')['environment'],
                              packages=p.read(p.SMOKE/'protocol.json')['environment']['packages'],
                              identities=dict(self.plan['controls'],preflight=H))
                decision = s.replay(records,self.plan,LIMIT,True)
                state = dict(plan=self.plan, files=files, device=device if records else None,
                             decision=decision,failure=None if decision else 'timeout',
                             exit=dict(host_peak=1,device_peak_sampled=1,compute_samples=1,status=0,elapsed=30.),
                             run=dict(gpu=2,minutes=90,checkouts={k:dict(source_commit='a'*40,dirty=False)
                                 for k in ('Distillation','LLMC','GRACE')}))
                t.write(root/'result.json',state)
                with patch.object(p,'ROOT',Path(tmp)), patch.object(s,'plan',return_value=self.plan):
                    folder = evidence.export(root)
                    self.assertEqual(evidence.verify(folder),state)
                    (folder/'summary.md').write_text('altered')
                    with self.assertRaisesRegex(ValueError,'Report drift'):
                        evidence.verify(folder)

    def test_ptq_window(self):
        from collections import Counter
        from types import SimpleNamespace as NS
        import torch
        from evaluation.protocols import video_pipeline as video
        from evaluation.protocols.video_memory_runtime import HostVideoInputs
        from experiments.native_ptq.worker import Study as Worker
        trial = Worker(None, {'policy':{'feature_reduction':{}}}, {}, LIMIT)
        trial.method = 'baseline'
        trial.pipeline = video.resolve()
        model = NS(lm_head=torch.nn.Identity(), generation_config=NS(eos_token_id=5))
        audit = Counter()
        trial.worker = model, audit, NS(tokenizer=NS(decode=lambda *a, **kw: None)), None
        name = 'tempcompass-0'
        case = s.base.a.controls()[name]

        def generate(model, inputs, decoder, policy, config, **kwargs):
            self.assertEqual(decoder, 'baseline')
            model.lm_head(torch.ones(1,1,8))
            audit.update(s.expected_counts([name],[2]))
            return torch.tensor([[4,5]]), dict(trace_identity=H,
                input_visual_tokens=case['original_input_visual_tokens'], input_text_tokens=case['input_text_tokens'],
                final_kv_bytes=(s.base.prompt(name)+1)*4096*28, vision_and_embedding_seconds=.00001,
                staging_seconds_before_decoder=.00001, prefill_seconds=.00001, decode_seconds=.00001,
                model_seconds=.00004)

        with patch.object(trial,'build',return_value=(HostVideoInputs(), {}, {'total':.01}, None)), \
                patch.object(video, '_generate', generate), patch.object(torch.cuda, 'empty_cache'), \
                patch.object(torch.cuda, 'synchronize'), patch.object(torch.cuda, 'reset_peak_memory_stats'), \
                patch.object(torch.cuda, 'max_memory_allocated',return_value=10), \
                patch.object(torch.cuda, 'max_memory_reserved',return_value=11):
            w = trial.window('ptq',[name],None)
            self.assertEqual(w['rows'][0]['packed'],784)
            self.assertEqual(w['dispatch']['encode_full'],224)
