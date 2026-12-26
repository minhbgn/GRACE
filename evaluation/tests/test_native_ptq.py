"""CPU-only PTQ arithmetic, activation lifetime and calibration checks."""
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch
import torch
from experiments.native_ptq import arithmetic as ref, backend, calibration


class Arithmetic(unittest.TestCase):
    def test_zero_ties_clipping_and_outliers(self):
        for bits, top in [(4,7),(8,127)]:
            x = torch.tensor([[0.]*6, [float(top), .5, -.5, 1.5, -1.5, .49999997],
                              [1.e-36]*6, [1.e6, 1., -1., 0., -1.e6, 1.]])
            q, s = ref.codes(x, bits)
            self.assertEqual(q[0].tolist(), [0]*6)
            self.assertEqual(s[:2].tolist(), [1., 1.])
            self.assertEqual(q[1].tolist(), [top, 1, -1, 2, -2, 0])
            self.assertEqual(s[2], torch.tensor(1.e-30))
            self.assertEqual(q[3].tolist(), [top, 0, 0, 0, -top, 0])

    def test_invalid_inputs(self):
        for x in [torch.tensor([[float('inf')]]),torch.tensor([[float('nan')]]),torch.ones(0,1)]:
            with self.assertRaises(ValueError):
                ref.codes(x)
        with self.assertRaises(ValueError):
            ref.codes(torch.ones(1,2), 3)
        with self.assertRaises(ValueError):
            ref.reference(torch.ones(1,2), torch.ones(1,2,dtype=torch.int8), torch.zeros(1))

    def test_all_nibbles_and_padding(self):
        q = torch.arange(-7,8,dtype=torch.int8)[None,:]
        packed = ref.pack4(q)
        self.assertEqual(packed[0,0].item(), 0xa9)
        self.assertEqual(packed[0,-1].item(), 7)
        self.assertTrue(torch.equal(ref.unpack4(packed,15),q))
        for value in [8, 16]:
            with self.assertRaises(ValueError):
                ref.unpack4(torch.tensor([[value]], dtype=torch.uint8),1)
        with self.assertRaises(ValueError):
            ref.pack4(torch.tensor([[-8]], dtype=torch.int8))

    def test_widest_and_cancellation(self):
        for bits,top in [(8,127),(4,7)]:
            x = torch.full((1,12288),float(top))[:,::2]
            q = torch.full((2,6144),top,dtype=torch.int8)
            q[1, ::2] *= -1
            actual = ref.reference(x,q,torch.ones(2),torch.tensor([0., 1.25]),bits)
            self.assertTrue(torch.equal(actual,torch.tensor([[6144*top*top,1.25]]).bfloat16()))

    def test_smoothing_equivalence_and_all_consumers(self):
        g = torch.Generator().manual_seed(42)
        x = torch.randn(5,16,generator=g)
        norm = torch.randn(16,generator=g)
        weights = [torch.randn(n,16,generator=g) for n in (12,7,7)]
        changed, updated, d = ref.smooth(norm, weights, (norm*x).abs().amax(0))
        for w, v in zip(weights,updated):
            torch.testing.assert_close((x*norm) @ w.T, (x*changed) @ v.T)
        self.assertTrue((d > 0).all())

    def test_calibration_overlap_and_source(self):
        ids = [f'{i:064x}' for i in range(129)]
        data = dict(bf16='a'*64, preprocessing='b'*64, images=ids[:64], videos=ids[64:128],
                    excluded=ids[128:], seed=42, maxima=[[1.]*2048]*56)
        receipt = calibration.receipt(data)
        self.assertEqual(receipt, calibration.receipt(data))
        calibration.validate(receipt, data['bf16'])
        with self.assertRaises(ValueError):
            calibration.validate(receipt, 'c'*64)
        data['excluded'] = ids[-2:]
        with self.assertRaises(ValueError):
            calibration.receipt(data)

    def test_fold(self):
        norm = torch.nn.Linear(3,1,bias=False)
        norm.weight = torch.nn.Parameter(torch.ones(3))
        layers = [torch.nn.Linear(3,2,bias=False) for _ in range(3)]
        original = [m.weight.detach().clone() for m in layers]
        with torch.no_grad(), patch.object(calibration,'groups',return_value=[(norm,layers)]):
            calibration.fold(None,dict(maxima=[[1.,2.,3.]]))
        for m, old in zip(layers,original):
            torch.testing.assert_close(norm.weight*m.weight,old)


class Reuse(unittest.TestCase):
    def test_no_cross_invocation_cache(self):
        state = backend.Inputs(3)
        x = torch.zeros(1,3)
        for i in range(4):
            x.add_(1)
            values = [state.get(j, x, lambda t: t.clone()) for j in range(3)]
            self.assertTrue(all(v is values[0] for v in values))
            self.assertIsNone(state.source)
            self.assertEqual(values[0][0,0], i+1)

    def test_changed_or_reordered_input(self):
        state = backend.Inputs(2)
        x = torch.zeros(1,3)
        for other in (x.clone(), x):
            state.get(0,x,torch.clone)
            if x is other:
                x.add_(1)
            with self.assertRaises(ValueError):
                state.get(1,other,torch.clone)
            self.assertIsNone(state.source)
        with self.assertRaises(ValueError):
            state.get(1,x,torch.clone)

    def test_kernel_proof(self):
        for opcode in ['.s32.u8.u8.s32', '.f32.bf16.bf16.f32', '.s32.s4.s4.s32']:
            with self.assertRaises(ValueError):
                backend.proof(NS(asm={'ptx':'.target sm_80\nmma.sync'+opcode,'cubin':b'x'}))

    def test_cpu_and_bad_buffer_rejection(self):
        q = torch.zeros((1024,2048),dtype=torch.int8)
        shared = backend.Inputs(1)
        mod = backend.Linear((q,torch.ones(1024),None), {}, shared, 0)
        with self.assertRaisesRegex(ValueError,'Invalid PTQ activation'):
            mod(torch.ones(1,2048).bfloat16())
        q[0,0] = -128
        with self.assertRaises(ValueError):
            backend.Linear((q,torch.ones(1024),None), {}, shared, 0)

    def test_synthetic_decoder_export_reload_and_cleanup(self):
        from experiments.packed_w8_speed import backend as old
        from experiments.native_ptq import study
        shapes = {(2,1):56, (2,2):56, (2,6):56, (6,2):28}

        def make():
            layers = []
            for _ in range(28):
                def linear(k,n):
                    return torch.nn.Linear(k,n,bias=False,dtype=torch.bfloat16)
                layers.append(NS(self_attn=NS(q_proj=linear(2,2), k_proj=linear(2,1),
                                             v_proj=linear(2,1), o_proj=linear(2,2)),
                                 mlp=NS(gate_proj=linear(2,6),up_proj=linear(2,6),down_proj=linear(6,2))))
            return NS(config=NS(),model=NS(language_model=NS(layers=layers)))

        with patch.object(old,'SHAPES',shapes), patch.object(backend,'SHAPES',shapes):
            model = make()
            packed, digest = backend.pack(model)
            self.assertEqual(backend.pack(model)[1], digest)
            self.assertEqual(len(packed),196)
            with self.assertRaises(ValueError):
                backend.install(model,packed[:-1])
            backend.install(model,packed)
            modules = old.projections(model)
            self.assertIs(modules[0].inputs, modules[2].inputs)
            self.assertIs(modules[4].inputs, modules[5].inputs)
            self.assertIsNot(modules[0].inputs, modules[7].inputs)
            choices = {old.key(k):study.CONFIGS[0] for k in shapes}
            with self.assertRaisesRegex(ValueError,'Unconsumed'):
                with backend.dispatch(model,choices):
                    modules[0].inputs.get(0,torch.ones(2,2),torch.clone)
            self.assertTrue(all(m.config is None and m.inputs.source is None for m in modules))
