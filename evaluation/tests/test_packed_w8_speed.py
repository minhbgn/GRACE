"""Local tests with synthetic timing, profiler, module and transfer fixtures."""
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import sys

from evaluation.protocols import postquant_images as p, video_trial as t
from evaluation.protocols.video_trial_profile import summarize
from experiments.packed_w8_speed import backend as b, evidence, run, study

H = 'a'*64


def profile_row(n, cost):
    def row(device):
        return dict(calls=n, cpu_us=0 if device else 25, device_us=cost if device else 0,
                    annotation=True, legacy=False)
    return summarize(dict(cpu=[row(False)], cuda=[row(True)]))


def probe(arm, i, name):
    packed = arm == 'packed'
    ops = {'linear.'+b.key(s): profile_row(n, 25000 if packed else 2500) for s, n in b.SHAPES.items()}
    ops.update({'cache.update': profile_row(28, 2), 'aten::_scaled_dot_product_flash_attention': profile_row(28, 4)})
    return dict(case=name, output_text_tokens=2, packed_calls=study.calls(name, 2, arm)[0],
                trace=dict(operators=ops, chunk=128 if i else 1), witness=H, identity=H,
                peak_allocated=5, model_seconds=(.3 if packed else .2)*(128 if i else 1), prefill_seconds=(.2 if packed else .1)*(128 if i else 1))


def comparison(tol):
    return dict(passed=True, finite=True, max_abs=0., rms=0., mismatched_elements=0, atol=tol, rtol=tol,
                actual_dtype='torch.bfloat16', expected_dtype='torch.bfloat16')


def tune(shape):
    trials = [dict(config=list(c), ms=[i+1]*7, control_exact=True, bf16_mma=True,
                   oracle=comparison(.03)) for i, c in enumerate(b.CONFIGS)]
    trials[0]['synthetic'] = {name: comparison(.02) for name in ('random', 'zero', 'cancellation')}
    return dict(shape=b.key(shape), trials=trials, winner=trials[0]['config'], packed_ms=[9]*7, dense_ms=[2]*7)


def gate(name):
    result = dict(case=name, trace=probe('bf16', study.PROBES.index(name), name)['trace'], control=H, fast=H, optimized=study.calls(name, 2, 'fast')[1],
                  logits=[comparison(.03)]*2, differences=dict(positions=0, mask=0, features=[0]*4, logits=[0]*2))
    if name == study.PROBES[0]:
        rows = [512, 512, 210, 1]
        checks = [dict(input_shape=[1, m, 2048], weight_reconstruction=comparison(0),
                       packed_vs_fp32=comparison(.03)) for m in rows]
        records = {f'model.language_model.layers.{i}.{path}':checks for i in range(28)
                   for path in ('self_attn.q_proj', 'self_attn.k_proj', 'self_attn.v_proj', 'self_attn.o_proj',
                                'mlp.gate_proj', 'mlp.up_proj', 'mlp.down_proj')}
        result.update(records=records, arithmetic=dict(modules=196, rows=rows, checks=p.digest(records)))
    return result


def window(arm, names, fixed):
    rows = []
    for name in names:
        steps = fixed or 2
        packed, fast = study.calls(name, steps, arm)
        rows.append(dict(case=name, identity=H, prompt=study.prompt(name), steps=steps, packed=packed,
                         fast=fast, peak=(21 if arm == 'bf16' else 19)*t.GIB, reserved=22*t.GIB,
                         kv_bytes=(study.prompt(name)+steps-1)*28*4096, request=.05, ttft=.02, model=.03,
                         wait=.01, cpu=.01, prefill=.01, vision=.01, staging=0., decode=.01))
    return dict(arm=arm, fixed=fixed, seconds={'bf16':1.1, 'packed':1.3, 'fast':1.}[arm], rows=rows)


def stages(plan):
    records = []
    def add(stage, data):
        records.append(dict(stage=stage, elapsed=.1, data=data))
    diagnostic = {}
    for arm in study.DIAGNOSTICS:
        diagnostic[arm] = [probe(arm, i, name) for i, name in enumerate(study.PROBES)]
        add('diagnostic', dict(arm=arm, probes=diagnostic[arm]))
    add('attribution', study.attribution(diagnostic))
    for shape in b.SHAPES:
        add('tune', tune(shape))
    for name in study.PROBES:
        add('gate', gate(name))
    for i, order in enumerate(plan['rounds']):
        for arm in order:
            inputs = [dict(case=name, identity=H, seconds=1.) for block in study.BLOCKS
                      for name in plan['init']['queues'][block]]
            add('round', dict(arm=arm, number=i+1, inputs=inputs, windows=[
                window(arm, names, fixed) for names, fixed in study.schedule(plan)]))
    return records


class Protocol(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.plan = study.plan()

    def test_grid_coverage(self):
        for k, n in b.SHAPES:
            for bm, bn, bk, gm, *_ in b.CONFIGS:
                self.assertEqual((512%(bm*gm), n%bn, k%128, 128%bk), (0, 0, 0, 0))
                cols = n//bn
                coords = {(idx//(gm*cols)*gm+idx%gm, idx//gm%cols) for idx in range(512//bm*cols)}
                self.assertEqual(coords, {(i,j) for i in range(512//bm) for j in range(cols)})

    def test_frozen_geometry(self):
        self.assertEqual(self.plan['init']['video_pipeline']['preset'], 'B+C2+D')
        self.assertFalse(self.plan['init']['pruning'] or self.plan['benchmark_authorized'])
        cases = [name for names, fixed in study.schedule(self.plan) if fixed is None for name in names]
        self.assertEqual(sum(study.calls(name, 2, 'fast')[1] for name in cases), 656*196)
        self.assertEqual(sum(study.calls(name, 2, 'packed')[0] for name in cases), 132496)
        self.assertEqual(study.calls('tempcompass-0', 32, 'fast'), (34*196, 392))

    def test_attribution_stop(self):
        records = stages(self.plan)
        diagnostic = {r['data']['arm']:r['data']['probes'] for r in records[:3]}
        diagnostic['packed'][1]['prefill_seconds'] = .1
        records[3]['data'] = study.attribution(diagnostic)
        self.assertEqual(evidence.replay(records[:4], self.plan, 30*t.GIB)['outcome'], 'insufficient_attribution')
        with self.assertRaisesRegex(ValueError, 'Unexpected tuning'):
            evidence.replay(records, self.plan, 30*t.GIB)

    def test_incomplete_and_tampering(self):
        for index, change in [
            (0, lambda d: d['probes'][1]['trace']['operators'].pop('linear.2048x2048')),
            (3, lambda d: d.update(proceed=False)),
            (4, lambda d: d.update(winner=list(b.CONFIGS[2]))),
            (8, lambda d: d.update(fast='b'*64)),
            (9, lambda d: d['logits'][0].update(passed=False)),
            (10, lambda d: d.update(number=2)),
            (12, lambda d: d['windows'][0]['rows'][0].update(fast=0)),
            (15, lambda d: d['windows'][3]['rows'][0].update(identity='b'*64))]:
            records = stages(self.plan)
            change(records[index]['data'])
            with self.subTest(index=index), self.assertRaises((ValueError, KeyError)):
                evidence.replay(records, self.plan, 30*t.GIB)
        with self.assertRaises(ValueError):
            evidence.replay(records[:10], self.plan, 30*t.GIB)
        self.assertIsNone(evidence.replay(records[:10], self.plan, 30*t.GIB, True))

    def test_two_orders_and_memory(self):
        records = stages(self.plan)
        decide = lambda: evidence.replay(records, self.plan, 30*t.GIB)['outcome']
        self.assertEqual(decide(), 'pilot_target')
        records[13]['data']['windows'][0]['seconds'] = 1.4
        self.assertEqual(decide(), 'packed_improvement')
        records[13]['data']['windows'][2]['rows'][0]['peak'] = 21*t.GIB
        self.assertEqual(decide(), 'reject')

    def test_bundle(self):
        records = stages(self.plan)
        with TemporaryDirectory() as tmp:
            root = Path(tmp)/'test'
            root.mkdir()
            files = {}
            for i, row in enumerate(records):
                path = root/f'stage-{i:02}.json'
                t.write(path, row)
                files[path.name] = evidence.inventory(path)
            device = dict(total=40*t.GIB, limit=36*t.GIB, gpu_uuid_hash=H,
                          packages=p.read(p.SMOKE/'protocol.json')['environment']['packages'],
                          environment=p.read(p.SMOKE/'gate.json')['environment'],
                          identities=dict(self.plan['init']['model_identities'], preflight=H, policy=H, videos=H))
            state = dict(plan=self.plan, files=files, failure=None, device=device,
                         decision=evidence.replay(records, self.plan, device['limit']),
                         exit=dict(host_peak=1, device_peak_sampled=1, compute_samples=1, status=0, elapsed=50),
                         run=dict(gpu=2, minutes=180, checkouts={n:dict(source_commit='a'*40, dirty=False)
                                   for n in ('GRACE','LLMC','Distillation')}))
            t.write(root/'result.json', state)
            with patch.object(p, 'ROOT', Path(tmp)), patch.object(study, 'plan', return_value=self.plan):
                folder = evidence.export(root)
                (folder/'stage-03.json').write_text('{}')
                with self.assertRaisesRegex(ValueError, 'hash mismatch'):
                    evidence.verify(folder)

    def test_launch_guards(self):
        with self.assertRaises(ValueError):
            run.attempt('../bad')
        with self.assertRaises(ValueError):
            run.run(SimpleNamespace(gpu=2, minutes=181))
        with patch.object(run, 'reviewed_plan', return_value=self.plan), self.assertRaisesRegex(ValueError, 'digest'):
            run.run(SimpleNamespace(gpu=2, minutes=180, digest='x'))


class Dispatch(unittest.TestCase):
    def test_dispatch_and_cleanup(self):
        import torch
        from evaluation.protocols.qat_w8_runtime import QATW8Linear
        audit = dict(fused_calls=0)
        layer = QATW8Linear(torch.zeros(1024, 2048, dtype=torch.int8), torch.ones(1024, 16), None, audit)
        table = {b.key(shape): b.CONFIGS[0] for shape in b.SHAPES}
        launch = lambda x, m, c: (x[:, :1024], None)
        fake = SimpleNamespace(launch=launch)
        with patch.object(b, 'projections', return_value=[layer]), patch.dict(sys.modules, {
                'experiments.packed_w8_speed.kernel':fake}):
            with self.assertRaisesRegex(ValueError, 'Invalid backend'):
                with b.optimized(None, audit, table, dict(b.PRECISION, activation='int8')):
                    pass
            with self.assertRaisesRegex(RuntimeError, 'no fallback'):
                with b.optimized(None, audit, table, b.PRECISION):
                    result = layer(torch.zeros(1,512,2048,dtype=torch.bfloat16))
                    self.assertEqual(result.shape, (1,512,1024))
                    self.assertEqual(audit['optimized_calls'], 1)
                    layer(torch.ones(1,1,2048,dtype=torch.bfloat16))
            self.assertNotIn('forward', vars(layer))
            self.assertEqual(audit, dict(fused_calls=1))
            with self.assertRaises(ValueError):
                b.check_buffers(torch.ones(512,2048,dtype=torch.bfloat16), layer, b.CONFIGS[0])

    def test_measured_window_uses_real_suite_adapter(self):
        import torch
        from evaluation.protocols import video_pipeline as pipeline
        from evaluation.protocols.video_memory_runtime import HostVideoInputs
        from experiments.packed_w8_speed.worker import Study
        trial = Study(None, {'policy':{'feature_reduction':{}}}, {'tempcompass-0':None}, 30*t.GIB)
        trial.method = 'unpruned_w8'
        trial.identities = {}
        trial.pipeline = pipeline.resolve()
        model = SimpleNamespace(lm_head=torch.nn.Identity(), generation_config=SimpleNamespace(eos_token_id=5))
        audit = dict(fused_calls=0, optimized_calls=0, converted_modules=196,
                     exact_export_reconstruction=True, integer_storage='int8', activation_dtype='BF16 only',
                     sidecar_sha256=H)
        trial.worker = model, audit, SimpleNamespace(tokenizer=SimpleNamespace(decode=lambda *a,**kw: None)), None
        name = 'tempcompass-0'
        case = study.a.controls()[name]

        def generate(model, inputs, decoder, policy, config, **kwargs):
            model.lm_head(torch.ones(1,1,8))
            audit['fused_calls'] += 784
            audit['optimized_calls'] += 392
            return torch.tensor([[4,5]]), dict(trial_execution=config.receipt(), trace_identity=H,
                input_visual_tokens=case['original_input_visual_tokens'], input_text_tokens=case['input_text_tokens'],
                final_kv_bytes=(study.prompt(name)+1)*4096*28, vision_and_embedding_seconds=.00001,
                staging_seconds_before_decoder=.00001, prefill_seconds=.00001, decode_seconds=.00001,
                model_seconds=.00004)

        with patch.object(pipeline, 'prepare', return_value=(HostVideoInputs(), {}, {'total':.01}, None)), \
                patch.object(pipeline.trial, 'check_case'), patch.object(pipeline, '_generate', generate), \
                patch.object(torch.cuda, 'empty_cache'), patch.object(torch.cuda, 'synchronize'), \
                patch.object(torch.cuda, 'reset_peak_memory_stats'), \
                patch.object(torch.cuda, 'max_memory_allocated', return_value=10), \
                patch.object(torch.cuda, 'max_memory_reserved', return_value=11):
            result = trial.window('fast', [name], None)
            self.assertEqual(result['rows'][0]['fast'], 392)
            self.assertEqual(result['rows'][0]['steps'], 2)

    def test_trace_one_chunk(self):
        import torch
        from experiments.packed_w8_speed import diagnostics
        class DynamicLayer:
            def update(self):
                torch.ones(1)

        class Decoder(torch.nn.Module):
            def forward(self, inputs_embeds):
                mask()
                for layer in linears:
                    layer(inputs_embeds)
                for _ in range(28):
                    DynamicLayer().update()

        def mask():
            torch.ones(1)

        linears = [torch.nn.Linear(1,1) for _ in range(196)]
        decoder = Decoder()
        model = SimpleNamespace(model=SimpleNamespace(language_model=decoder))
        modules = {'transformers.cache_utils':SimpleNamespace(DynamicLayer=DynamicLayer),
                   'transformers.masking_utils':SimpleNamespace(create_causal_mask=mask, sdpa_mask=mask)}
        output = {}
        with patch.dict(sys.modules, modules), patch.object(diagnostics, 'projections', return_value=linears):
            with diagnostics.trace_chunk(model, 2, output, cuda=False):
                for _ in range(3):
                    decoder(inputs_embeds=torch.zeros((1,512,1)))
        ops = output['operators']
        self.assertEqual(ops['linear.1x1']['calls'], 196)
        self.assertEqual(ops['cache.update']['calls'], 28)
        self.assertEqual(ops['mask.sdpa']['calls'], 1)
        self.assertIsNone(sys.getprofile())
