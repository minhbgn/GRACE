"""CPU-only trial checks with synthetic media and a randomly initialized small Qwen3-VL."""
from dataclasses import replace
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import threading
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch

from evaluation.protocols import postquant_images as p
from evaluation.protocols.postquant_video_worker import measured_once, streamed_vision
from evaluation.protocols.video_reducers import measured_video
from evaluation.protocols.video_trial_inputs import CANDIDATES, REFERENCE, ordered, prepare
from evaluation.protocols.video_trial_profile import summarize
from evaluation.protocols.video_trial_runtime import AppendLayer, generate, vision
from evaluation.tests.check_video_trial import check_arithmetic, compare_tensors, trace_identity
from evaluation.tests import test_video_reducers as fixtures
from evaluation.tests.check_video_fastv_w8 import capture_logits


class Scheduling(unittest.TestCase):
    def test_prefix_and_profile(self):
        from unittest.mock import Mock
        meta = dict(frames=[1, 2])
        journal = Mock(saved=[('a', {})], imported=[
            ('x', dict(fixed_output_profile_records=records, sampling_identity=p.digest(meta)))
            for records in ([], [1], [], [])])
        journal.reuse.return_value = ('b', {})
        for ahead in (True, False):
            done, built = [], []
            def build(i, req, stop):
                self.assertEqual(threading.current_thread() is threading.main_thread(), not ahead)
                built.append(i)
                return i, meta
            def consume(i, req, mode, value, wait):
                self.assertIs(threading.current_thread(), threading.main_thread())
                done.append(mode)
            ordered([], build, consume, journal=journal, ahead=ahead)
            ordered(range(5), build, consume, journal=journal, ahead=ahead)
            self.assertEqual(done, ['restored', 'imported', 'profile', 'imported', 'fresh'])
            self.assertEqual(built, [2, 4])
        journal.imported[2][1]['sampling_identity'] = 'bad'
        with self.assertRaisesRegex(ValueError, 'sampling'):
            ordered([2], build, consume, ahead=False, first=2, journal=journal)

    def test_bounded_and_cancelled(self):
        started, stopped = threading.Event(), threading.Event()
        built = []
        def build(i, req, stop):
            built.append(i)
            if i == 1:
                started.set()
                if stop.wait(3):
                    stopped.set()
            return i
        def consume(*args):
            self.assertTrue(started.wait(3))
            self.assertEqual(built, [0, 1])
            raise KeyboardInterrupt
        with self.assertRaises(KeyboardInterrupt):
            ordered(range(10), build, consume, ahead=True)
        self.assertTrue(stopped.is_set())
        self.assertEqual(built, [0, 1])

    def test_failed_future(self):
        committed = []
        def build(i, req, stop):
            if i == 1:
                raise RuntimeError('reader failed')
        with self.assertRaisesRegex(RuntimeError, 'reader failed'):
            ordered(range(5), build, lambda i, *_: committed.append(i), ahead=True)
        self.assertEqual(committed, [0])


class Processor:
    vision_start_token, video_token, vision_end_token = '<s>', '<v>', '</s>'
    video_token_id = 121
    def __init__(self):
        self.video_processor = SimpleNamespace(patch_size=16, merge_size=2, temporal_patch_size=2)

    def _calculate_timestamps(self, indices, fps, merge):
        return [i/fps for i in indices[::merge]]

    def apply_chat_template(self, messages, **kwargs):
        return '<s><v></s>' + messages[0]['content'][1]['text']

    def tokenizer(self, text, **kwargs):
        return dict(input_ids=[1, 3]+[121]*text.count('<v>'))

    def __call__(self, text, videos, videos_kwargs, **kwargs):
        x, = videos
        t, _, h, w = x.shape
        grid = [(t+1)//2, h//16, w//16]
        return dict(video_grid_thw=torch.tensor([grid]), pixel_values_videos=x.float(),
                    input_ids=torch.tensor([[1, *[121]*(grid[0]*grid[1]*grid[2]//4), 3]]))


class Preparation(unittest.TestCase):
    def test_actual_reference_builder_and_bounded_batches(self):
        data = torch.randint(0, 256, (17, 45, 73, 3), dtype=torch.uint8).numpy()
        calls, batches = [], []
        class Reader:
            def __init__(self, path, ctx, num_threads):
                calls.append(num_threads)
            def __len__(self):
                return len(data)
            def get_avg_fps(self):
                return 4.
            def __getitem__(self, i):
                return SimpleNamespace(shape=data[i].shape, asnumpy=lambda: data[i])
            def get_batch(self, ids):
                batches.append(len(ids))
                return SimpleNamespace(asnumpy=lambda: data[ids])
        with TemporaryDirectory() as folder, patch.dict(sys.modules,
                decord=SimpleNamespace(VideoReader=Reader, cpu=int)):
            path = Path(folder)/'video.mp4'
            path.write_bytes(b'fixture')
            def run(config, instrument):
                calls.clear()
                batches.clear()
                return prepare(Processor(), dict(asset=dict(path=str(path)), prompt='sample'),
                               dict(video_fps=2, max_new_tokens=256, image_max_pixels=589824),
                               'fastv', config, threading.Event(), witness=True, instrument=instrument)
            original, meta, _, witness = run(REFERENCE, False)
            self.assertEqual(meta['frame_indices'], list(range(0, 17, 2)))
            for name in ('lookahead', 'reader', 'threads-2', 'threads-4', 'indexed-2', 'indexed-4',
                         'resize-2', 'resize-4'):
                config = CANDIDATES[name]
                inputs, actual, _, receipt = run(config, True)
                self.assertEqual(calls, [config.threads]*config.readers)
                self.assertTrue(max(batches, default=0) <= config.indexed)
                self.assertEqual(actual, meta)
                self.assertEqual(receipt, witness)
                self.assertTrue(torch.equal(inputs['input_ids'], original['input_ids']))


class ExecutionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        fixtures.VideoReducers.setUpClass()
        cls.model, cls.policy = fixtures.VideoReducers.model, fixtures.VideoReducers.policy
        cls.model.config.text_config.max_position_embeddings = 4096

    def fixture(self, count):
        inputs = fixtures.VideoReducers.vision_inputs(7, 4, 8, count-141)
        inputs['_video_adaptation'] = dict(temporal_groups=7)
        self.assertEqual(inputs['input_ids'].numel(), count)
        return inputs

    @torch.inference_mode()
    def test_real_encoder_and_all_reducers(self):
        inputs = self.fixture(513)
        for method in p.FOLLOWUP:
            with streamed_vision(self.model), capture_logits(self.model) as logits:
                if method in ('baseline', 'fastv'):
                    ids, trace = measured_once(self.model, inputs, method, 3, fixed=True,
                                               retention=1. if method == 'baseline' else .1)
                else:
                    ids, trace = measured_video(self.model, inputs, method, 3, self.policy, fixed=True, retention=.1)
            for name in ('lookahead', 'vision-buffers', 'features', 'boundary', 'append-kv', 'mask'):
                with self.subTest(name=name, method=method):
                    cfg = CANDIDATES[name]
                    with capture_logits(self.model) as actual:
                        result, t = generate(self.model, inputs, method, self.policy, cfg, fixed=True, cap=3)
                    self.assertTrue(torch.equal(result, ids))
                    torch.testing.assert_close(actual, logits, rtol=0, atol=0)
                    trace_identity(method, t, result, cfg, 7, kv_bytes=64)
                    for key in ('cache_lengths_by_step', 'selection_events', 'selected_positions',
                                'selected_visual_ids_by_step', 'reentered_visual_tokens_by_step'):
                        if key in trace:
                            self.assertEqual(trace[key], t[key])

    @torch.inference_mode()
    def test_longer_shape_one_position_tail_and_grouping(self):
        for size in (1024, 2048):
            inputs = self.fixture(size+1)
            for method in ('baseline', 'fastv'):
                reference = []
                with capture_logits(self.model) as expected:
                    ids, _ = generate(self.model, inputs, method, self.policy, REFERENCE,
                                      fixed=True, cap=2, capture=reference.append)
                for name in (f'prefill-{size}', 'vision-2', 'vision-4', 'vision-8'):
                    cfg = CANDIDATES[name]
                    observed = []
                    with capture_logits(self.model) as logits:
                        output, t = generate(self.model, inputs, method, self.policy, cfg,
                                             fixed=True, cap=2, capture=observed.append)
                    trace_identity(method, t, output, cfg, 7, kv_bytes=64)
                    self.assertTrue(torch.equal(ids, output))
                    compare_tensors((reference[0], expected), (observed[0], logits), method,
                                    same_vision=cfg.groups == 1)

    def test_capacity_and_gate_failures(self):
        layer = AppendLayer(5)
        x = torch.randn(1, 2, 2, 8)
        keys, _ = layer.update(x, x)
        more, _ = layer.update(x, x)
        self.assertEqual(keys.data_ptr(), more.data_ptr())
        self.assertEqual(more.shape[-2], 4)
        with self.assertRaises(ValueError):
            layer.update(x, x)
        with self.assertRaises(ValueError):
            generate(self.model, {}, 'fastv', self.policy, replace(REFERENCE, chunk=8192))
        original = self.model.model.get_video_features
        with self.assertRaises(ValueError), vision(self.model, CANDIDATES['vision-buffers']):
            self.model.model.get_video_features(x, torch.tensor([[1, 4, 4]]))
        self.assertEqual(original, self.model.model.get_video_features)
        records = {i: [dict(input_shape=[1,n,128], weight_reconstruction=dict(passed=True),
                             packed_vs_fp32=dict(passed=True)) for n in (2048, 7, 1)] for i in range(196)}
        check_arithmetic(records, list(records), 2048, 2055)
        records[0][0]['input_shape'][1] = 512
        with self.assertRaises(ValueError):
            check_arithmetic(records, list(records), 2048, 2055)

    @torch.inference_mode()
    def test_profiler_observes_real_cpu_dispatch_and_cleans_up(self):
        from evaluation.tests.check_video_trial import kernel_trace
        with kernel_trace(cuda=False) as trace:
            generate(self.model, self.fixture(153), 'fastv', self.policy, REFERENCE, cap=2, fixed=True)
        for key in ('trial.DynamicLayer.update', 'trial.chunk_attention_mask'):
            op = trace['operators'][key]
            self.assertGreater(op['cpu_us'], 0)
            self.assertEqual(op['rows']['cuda'], [])
            self.assertEqual(op['calls'], sum(row['calls'] for row in op['rows']['cpu']))
        self.assertIsNone(sys.getprofile())


class TrialReceipts(unittest.TestCase):
    def test_budget_and_foreign_process(self):
        from evaluation.runners.run_video_trial import check_gpu
        state = dict(device='2, gpu, A100, 100, 40000', processes='123, python, 100')
        self.assertEqual(check_gpu(state, 123), 100*1024**2)
        with self.assertRaises(ValueError):
            check_gpu(state, 999)
        with self.assertRaises(ValueError):
            check_gpu(dict(state, device='2, gpu, A100, 36000, 40000'), 123)

    def test_fresh_export_summary_and_tampering(self):
        from evaluation.audits import export_video_trial as export
        from evaluation.protocols import postquant_videos as v, video_trial as t
        spec = t.protocol('lookahead', v.screen(p.read(p.STATIC/'protocol.json')))
        sha = p.digest('fixture')
        spec.update(preflight=sha, bf16=sha, w8=sha, policy=sha, parent_gate=sha)
        cpu = dict(identity=sha, stages=dict(total=1.))
        inputs = {m:[dict(reference=cpu, candidate=cpu)]*4 for m in t.METHODS}
        exit_data = dict(status=0, elapsed=10, seconds_allowed=60, host_limit=1024,
                         host_peak=100, device_peak_sampled=512)
        device = dict(environment=p.read(p.SMOKE/'gate.json')['environment'], total=10240, limit=9216)
        with TemporaryDirectory() as folder:
            root = Path(folder)/'attempt'
            root.mkdir()
            for key, value in [('protocol',spec), ('inputs',inputs), ('exit',exit_data), ('device',device)]:
                t.write(root/(key+'.json'), value)
            records = {str(i): [dict(input_shape=[1,n,128], weight_reconstruction=dict(passed=True),
                        packed_vs_fp32=dict(passed=True)) for n in [512]*6+[383, 1]] for i in range(196)}
            t.write(root/'arithmetic.json', records)
            for method in t.METHODS:
                rows, checks = [], []
                for case in spec['cases']:
                    n = case['original_input_visual_tokens']
                    item = dict(identity=sha, output_text_tokens=2, peak_allocated=10, peak_reserved=12,
                                packed_calls=int(method=='fastv'), model_seconds=1., input_visual_tokens=(
                                    n if method=='baseline' else round(n*.1)))
                    rows.append(dict(item, request_seconds=2., cpu_seconds=1., wait_seconds=.5,
                                     ttft_seconds=1., serial_service_seconds=2., host_peak_rss=100))
                    op = summarize(dict(cpu=[dict(calls=1, cpu_us=1., device_us=2.,
                                                 annotation=False, legacy=False)], cuda=[]))
                    fixed = dict(item, kernels=dict(operators={'aten::_scaled_dot_product_fake':op},
                                                   transfers=dict(h2d_count=1)))
                    checks.append(dict(reference=fixed, candidate=fixed,
                                       max_abs=dict(positions=0, mask=0, features=[0]*4, logits=[0]*2)))
                if method == 'fastv':
                    checks[1]['arithmetic'] = check_arithmetic(records, list(records), 512, 3455)
                for i, check in enumerate(checks):
                    t.write(root/f'{method}-fixed-{i}.json', check)
                rounds = []
                for i, order in enumerate(t.ORDER):
                    pair = {}
                    for name in order:
                        pair[name] = dict(rows=rows, seconds=10. if name=='reference' else 8.)
                        t.write(root/f'{method}-{i}-{name}.json', pair[name])
                    rounds.append(pair)
                t.write(root/(method+'.json'), dict(wall_seconds=50., setup_seconds=1., diagnostic_seconds=3.,
                                                      rounds=rounds, checks=checks))
            t.write(root/'receipt.json', dict(action='pilot', files={
                f.name:p.audit.sha(f) for f in root.glob('*.json')}))
            data = export.read_completed(root, 'pilot')
            self.assertEqual(export.summary(data)['fastv']['paired_speedup']['median'], 1.25)
            op = data['fastv']['checks'][1]['reference']['kernels']['operators']['aten::_scaled_dot_product_fake']
            with patch.dict(op, cpu_us=0):
                with self.assertRaisesRegex(ValueError, 'Profiler summary drift'):
                    export.validate_method('fastv', data['fastv'], spec, device['limit'])
            with patch.object(p,'ROOT',Path(folder)), patch.object(export,'read_completed',return_value=data):
                out = export.export(root)
                self.assertFalse(export.verify(out)['protocol']['quality_pass'])
                with (out/'trial.json').open('ab') as stream:
                    stream.write(b' ')
                with self.assertRaises(ValueError):
                    export.verify(out)
            data['baseline']['checks'][0]['max_abs']['features'][1] = 1.
            with self.assertRaises(ValueError):
                export.validate_method('baseline', data['baseline'], spec, device['limit'])
            with (root/'protocol.json').open('ab') as stream:
                stream.write(b' ')
            with self.assertRaisesRegex(ValueError, 'bytes'):
                export.read_completed(root, 'pilot')
