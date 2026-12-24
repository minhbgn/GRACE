"""CPU-only checks of EXP-024. Every time, output and device below is simulated."""
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch

from evaluation.protocols import postquant_images as p, video_trial as t
from evaluation.tests import test_packed_w8_speed as old
from experiments.packed_w8_speed.exp024 import study as s, backend, evidence, run, worker

H = old.H
LIMIT = 36*t.GIB


def screen_data(plan, cost=1.):
    def trial(cfg):
        return dict(config=cfg, int8_mma=True, shared=20, total=[cost]*7,
                    scaled_dot=[.6]*7, oracle=dict(old.comparison(.01), atol=.001))
    def tail(size):
        return dict(rows=size, exact=True, oracle=old.comparison(.03), old=[4]*7, new=[2]*7)
    return {s.key(shape):dict(quant=[.1]*7, fast=[2]*7, codes_exact=True, workspace=512*(shape[0]+4),
            trials=[trial(c) for c in s.CONFIGS], tails=[tail(m) for m in plan['tails']]) for shape in s.SHAPES}


def stages(plan, cost=1.):
    records = []
    def add(stage, **data):
        records.append(dict(stage=stage, elapsed=1., data=data))
    def inputs(names):
        return [dict(case=name, identity=H, seconds=1.) for name in names]
    for arm in ('bf16','fast'):
        traces = [dict(old.probe(arm, 1, s.base.PROBES[1])['trace'], chunk=i) for i in s.CHUNKS]
        flags = [False,True,True,False] if arm == 'bf16' else [False,False]
        vision = dict(groups=s.base.a.controls()[s.LONG]['groups'], group_cuda_us=15., group_copy_us=2.,
                      runs=[dict(extra=f, wall=.1, thread=.01, stream_ms=100.) for f in flags])
        add('diagnostic', arm=arm, inputs=inputs([s.LONG,s.base.PROBES[1]]), vision=vision, traces=traces)
    results = screen_data(plan, cost)
    screen = s.screen(results, plan)
    add('tune', results=results, screen=screen)
    for arm in s.candidates(screen):
        for name in s.base.PROBES:
            gate = old.gate(name)
            packed, full = s.base.calls(name, 2, 'fast')
            gate.update(arm=arm, tails=196, integer=0, packed=packed, witness=H)
            if arm == 'a8':
                oracle = [dict(old.comparison(.01), atol=.001)]*196 if name == s.base.PROBES[0] else []
                gate.update(integer=full, fast='b'*64, features_exact=True, oracle=oracle)
            add('gate', **gate)
    for i, order in enumerate(s.orders(plan, screen), 1):
        for arm in order:
            windows = []
            for names,fixed in s.base.schedule(plan):
                w = old.window('bf16' if arm == 'bf16' else 'fast', names, fixed)
                full = sum(r['fast'] for r in w['rows'])
                w.update(arm=arm, dispatch=dict(integer_calls=full if arm=='a8' else 0,
                         tail_calls=196*len(names) if arm in ('tail','a8') else 0))
                if arm == 'a8':
                    w['seconds'] = .96
                    for r in w['rows']:
                        r['identity'] = 'b'*64
                windows.append(w)
            names = [n for block in s.base.BLOCKS for n in plan['init']['queues'][block]]
            add('round', number=i, arm=arm, windows=windows, inputs=inputs(names))
    return records


class Exp024(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.plan = s.plan()

    def test_contract(self):
        self.assertEqual(self.plan['minutes_cap'],90)
        self.assertEqual(sum(self.plan['tails']),2748)
        self.assertEqual(self.plan['init']['video_pipeline']['preset'],'B+C2+D')
        self.assertEqual(self.plan['rounds'][1], self.plan['rounds'][0][::-1])
        with self.assertRaises(ValueError):
            run.run(SimpleNamespace(gpu=2,minutes=91))
        with self.assertRaises(ValueError):
            run.attempt('../bad')

    def test_no_integer_advantage(self):
        records = stages(self.plan, 2.)
        self.assertEqual(len(records),11)
        result = s.replay(records,self.plan,LIMIT)
        self.assertEqual(result['a8_screen'],'no_speed_gain')
        self.assertEqual(set(result['candidates']),{'tail'})
        records.append(records[-1])
        with self.assertRaises(ValueError):
            s.replay(records,self.plan,LIMIT)

    def test_resource_failure(self):
        data = screen_data(self.plan)
        data['2048x2048']['trials'] = [dict(config=c, failure='resources') for c in s.CONFIGS]
        self.assertEqual(s.screen(data,self.plan)['reason'],'no_valid_kernel')

    def test_both_orders_and_memory(self):
        records = stages(self.plan)
        decide = lambda: s.replay(records,self.plan,LIMIT)['candidates']['a8']
        self.assertEqual(decide()['outcome'],'pilot_target')
        records[11]['data']['windows'][0]['seconds'] = 1.3
        self.assertFalse(decide()['speed'])
        records[11]['data']['windows'][0]['seconds'] = .96
        records[10]['data']['windows'][2]['rows'][0]['peak'] = 21*t.GIB
        self.assertFalse(decide()['memory'])

    def test_length_confound(self):
        records = stages(self.plan)
        for i in (10,11):
            r = records[i]['data']['windows'][0]['rows'][0]
            r.update(steps=1, packed=r['packed']-196, kv_bytes=r['kv_bytes']-4096*28)
        self.assertEqual(s.replay(records,self.plan,LIMIT)['candidates']['a8']['outcome'],'length_confounded')

    def test_reject_drift(self):
        for i, change in [
            (0,lambda d:d['vision']['runs'].pop()),
            (2,lambda d:d['results']['2048x2048']['trials'][0].update(int8_mma=False)),
            (2,lambda d:d['results']['2048x2048']['tails'][0].update(exact=False)),
            (2,lambda d:d['screen'].update(proceed=False)),
            (3,lambda d:d.update(fast='c'*64)),
            (5,lambda d:d['oracle'].pop()),
            (8,lambda d:d['inputs'][0].update(identity='c'*64)),
            (9,lambda d:d['windows'][0]['rows'][0].update(identity='c'*64)),
            (10,lambda d:d['windows'][1]['dispatch'].update(integer_calls=0)),
            (11,lambda d:d['windows'][0]['rows'][0].update(identity='c'*64))]:
            records = stages(self.plan)
            change(records[i]['data'])
            with self.subTest(i=i), self.assertRaises(ValueError):
                s.replay(records,self.plan,LIMIT)

    def test_controller_and_replay_agree(self):
        from contextlib import contextmanager

        for cost in (1., 3.):
            fixtures = stages(self.plan, cost)
            outputs = []
            order = iter(r['data'] for r in fixtures if r['stage'] == 'round')
            gates = iter(r['data'] for r in fixtures if r['stage'] == 'gate')
            diagnostics = iter(r['data'] for r in fixtures if r['stage'] == 'diagnostic')
            trial = worker.Study(None, {'policy':{}}, {}, LIMIT)
            trial.worker = (None, {})
            trial.input = lambda *args: None
            trial.probe = lambda *args: None
            trial.inputs = lambda _, names: [dict(case=n,identity=H,seconds=1.) for n in names]
            trial.diagnose = lambda arm: next(diagnostics)
            trial.gate = lambda *args: next(gates)
            trial.load = lambda arm: None

            @contextmanager
            def simulate(model, audit, plan, arm, choices):
                stage = next(order)
                self.assertEqual(stage['arm'], arm)
                rows = iter(stage['windows'])
                def window(mapped, names, fixed):
                    result = next(rows)
                    self.assertEqual(mapped, 'bf16' if arm == 'bf16' else 'fast')
                    for k, v in result['dispatch'].items():
                        audit[k] = audit.get(k,0)+v
                    return dict(result, arm=mapped)
                trial.window = window
                yield

            def save(stage, data):
                outputs.append(dict(stage=stage,data=data,elapsed=1.))
            with patch.object(backend,'dispatch',simulate), patch.object(backend,'tune',
                    return_value=fixtures[2]['data']['results']), redirect_stdout(StringIO()):
                decision = trial.execute(self.plan,SimpleNamespace(name='B+C2+D'),save)
            self.assertEqual(outputs,fixtures)
            self.assertEqual(decision,s.replay(outputs,self.plan,LIMIT))

    def test_export_and_failure_prefix(self):
        records = stages(self.plan)
        for i in range(len(records)):
            self.assertIsNone(s.replay(records[:i],self.plan,LIMIT,True))
            with self.assertRaises(ValueError):
                s.replay(records[:i],self.plan,LIMIT)
        for seq in (records, records[:4], []):
            with TemporaryDirectory() as tmp, redirect_stdout(StringIO()):
                root = Path(tmp)/'simulated'
                root.mkdir()
                files = {}
                for i,row in enumerate(seq):
                    path = root/f'stage-{i:02}.json'
                    t.write(path,row)
                    files[path.name] = evidence.inventory(path)
                device = dict(total=40*t.GIB,limit=LIMIT,gpu_uuid_hash=H,
                              environment=p.read(p.SMOKE/'gate.json')['environment'],
                              packages=p.read(p.SMOKE/'protocol.json')['environment']['packages'],
                              identities=dict(self.plan['init']['model_identities'],preflight=H,policy=H,videos=H))
                state = dict(plan=self.plan, files=files, device=device if seq else None,
                             decision=s.replay(seq,self.plan,LIMIT,True),failure=None if seq==records else 'timeout',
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


class Arithmetic(unittest.TestCase):
    def test_ties_zero_group_scales(self):
        x = torch.zeros(2,256,dtype=torch.bfloat16)
        x[1,[0,1,128,255]] = torch.tensor([127.,.5,-.5,-127.],dtype=x.dtype)
        codes, scales = backend.reference_codes(x)
        self.assertEqual(scales.tolist(),[1.,1.])
        self.assertEqual(codes[1,[0,1,128,255]].tolist(),[127,1,-1,-127])
        m = SimpleNamespace(qweight=torch.ones(256,1,dtype=torch.int8),
                            scales=torch.tensor([[.25],[.125]]),out_features=1)
        self.assertEqual(backend.reference(x,m).tolist(),[[0.],[16.]])

    def test_guards_restore(self):
        model = torch.nn.Linear(4,4)
        with self.assertRaisesRegex(RuntimeError,'FP16'):
            with worker.extra_guards(model,True):
                model(torch.zeros(1,4,dtype=torch.float16))
        self.assertFalse(hasattr(model,'_w8_allow_fp16'))
        self.assertFalse(model._forward_pre_hooks)

    def test_dispatch_cleanup(self):
        audit = dict(fused_calls=0)
        layer = backend.QATW8Linear(torch.zeros(1024,2048,dtype=torch.int8),torch.ones(1024,16),None,audit)
        plan = dict(winners={s.key(shape):list(backend.old.CONFIGS[0]) for shape in s.SHAPES})
        choices = dict.fromkeys(plan['winners'],s.CONFIGS[0])
        def fake(x,*args):
            return x[:,:1024],None
        with patch.object(backend.old,'projections',return_value=[layer]), patch.object(backend,'masked',fake), \
                patch.object(backend,'full',fake):
            with self.assertRaisesRegex(RuntimeError,'no fallback'):
                with backend.dispatch(None,audit,plan,'a8',choices):
                    for rows in (512,67):
                        self.assertEqual(layer(torch.ones(1,rows,2048)).shape,(1,rows,1024))
                    self.assertEqual(s.counts(audit),dict(integer_calls=1,tail_calls=1))
                    layer(torch.ones(1,1,2048))
            self.assertEqual(audit,dict(fused_calls=2))
            self.assertNotIn('forward',vars(layer))
