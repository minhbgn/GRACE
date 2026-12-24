"""Local CPU tests for configuration, actual queue scheduling and experiment initialization."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import current_thread, main_thread
from unittest import TestCase
from unittest.mock import patch

from evaluation.protocols import video_pipeline as video
from evaluation.protocols.video_memory_runtime import HostVideoInputs
from experiments.packed_w8_speed import initialize


class VideoDefaults(TestCase):
    def setUp(self):
        self.folder = Path(self.enterContext(TemporaryDirectory()))

    def test_default_and_one_run_override(self):
        settings = json.loads(video.DEFAULTS.read_text())
        original = video.resolve()
        self.assertEqual(original.execution, video.Execution(**settings))
        for name in video.PRESETS:
            self.assertEqual(video.resolve(name).name, name)
        self.assertEqual(video.resolve(), original)
        self.assertEqual(video.resolve('A').execution, video.Execution())
        with self.assertRaises(ValueError):
            video.resolve('B+C8+D')

    def test_invalid_defaults_fail_closed(self):
        path = self.folder/'defaults.json'
        good = dict(features_device=True, threads=2, ahead=True)
        with patch.object(video, 'DEFAULTS', path):
            for bad in [{}, dict(threads=2), dict(good, threads=True), dict(good, threads=3),
                        dict(good, ahead=1), dict(good, features_device='false'), dict(good, chunk=1024)]:
                path.write_text(json.dumps(bad))
                with self.subTest(bad=bad), self.assertRaises(ValueError):
                    video.resolve()

    def test_fresh_init_and_restore(self):
        path = self.folder/'defaults.json'
        path.write_text(json.dumps(dict(features_device=True, threads=2, ahead=True)))
        with patch.object(video, 'DEFAULTS', path), patch.object(initialize, 'HERE', self.folder):
            receipt = initialize.initialize('test')
            with self.assertRaises(FileExistsError):
                initialize.initialize('test')
            path.write_text(json.dumps(dict(features_device=False, threads=1, ahead=False)))
            self.assertEqual(video.resolve().name, 'A')
            plan, pipeline = initialize.load(receipt)
            self.assertEqual(pipeline.name, 'B+C2+D')
            self.assertTrue(plan['matches_exp022_selection'])
            self.assertFalse(plan['pruning'] or plan['gpu_dispatch'] or plan['scoring'])
            self.assertEqual(plan['retention'], dict(baseline=1., unpruned_w8=1.))
            self.assertEqual(plan['order'][0], list(reversed(plan['order'][1])))
            self.assertFalse(initialize.plan('A')['matches_exp022_selection'])
            plan['video_pipeline']['execution']['threads'] = 4
            receipt.write_text(json.dumps(plan))
            with self.assertRaisesRegex(ValueError, 'drift'):
                initialize.load(receipt)

    def test_manifest_and_unsafe_paths(self):
        with patch.object(initialize, 'MANIFEST_SHA', '0'*64), self.assertRaisesRegex(ValueError, 'manifest'):
            initialize.plan()
        with patch.object(initialize, 'plan', return_value={}), self.assertRaises(ValueError):
            initialize.initialize('../bad')

    def test_actual_ordered_queue_all_methods(self):
        # Only media and model operations are stand-ins. Exercise the real one-ahead scheduler.
        requests = [(dict(suite='tempcompass'), i) for i in range(3)]
        for method in video.METHODS:
            for preset in ('A', 'B+C2+D'):
                pipeline = video.resolve(preset)
                expected = 'baseline' if method == 'unpruned_w8' else method
                ahead = preset != 'A'
                audit = dict(runtime='BF16', fused_calls=0, converted_modules=0)
                if method != 'baseline':
                    audit.update(runtime='packed', converted_modules=196, integer_storage='int8',
                                 activation_dtype='BF16 only', exact_export_reconstruction=True,
                                 sidecar_sha256='0'*64)
                seen = []

                def prepare(proc, row, policy, decoder, config, stop):
                    self.assertEqual(proc, 'producer' if ahead else 'serial')
                    self.assertEqual(current_thread() is main_thread(), not ahead)
                    self.assertEqual(config.threads, 2 if ahead else 1)
                    self.assertEqual(decoder, expected)
                    return HostVideoInputs(index=row), {}, {}, None

                def generate(model, inputs, decoder, policy, cfg, **kwargs):
                    self.assertIs(current_thread(), main_thread())
                    self.assertEqual(decoder, expected)
                    self.assertEqual(cfg.features_device, ahead)
                    self.assertEqual((kwargs['fixed'], kwargs['cap']), (True, 32))
                    audit['fused_calls'] += int(method != 'baseline')
                    return inputs['index'], dict(trial_execution=cfg.receipt())

                def consume(i, case, ids, trace, stages, wait):
                    self.assertEqual(trace['video_method'], method)
                    self.assertEqual(trace['video_pipeline'], pipeline.execution.receipt())
                    seen.append((i, ids))

                with self.subTest(preset=preset, method=method), patch.object(video, 'prepare', prepare), \
                     patch.object(video.trial, 'check_case'), patch.object(video, '_generate', generate):
                    pipeline.run_suite((None, audit, 'serial', 'producer'), method, requests,
                                       dict(feature_reduction={}), consume, limit=1024,
                                       retention=1. if expected == 'baseline' else .1, fixed_tokens=32)
                    self.assertEqual(seen, [(0, 0), (1, 1), (2, 2)])

    def test_mixed_suite_wrong_model_and_unsupported_retention(self):
        worker = (None, dict(converted_modules=0, runtime='BF16'), None, None)
        requests = [(dict(suite=s), None) for s in ('tempcompass', 'videomme')]
        for method, retention, reason in [('baseline', 1., 'suite'), ('unpruned_w8', 1., 'packed'),
                                          ('fastv', .05, 'retention'), ('dynamic_fastv', .1, 'method')]:
            with self.subTest(method=method), self.assertRaisesRegex(ValueError, reason):
                video.resolve().run_suite(worker, method, requests, {}, None, limit=1024, retention=retention)
