"""Full packet tests: provenance, sampling, dispatch boundaries and curation."""
import copy
import gzip
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from evaluation.protocols import postquant_static as protocol
from evaluation.protocols.video_fastv_contract import (
    pack_indices, validate_gate_report, VIDEO_CONTRACT, EXECUTION,
    compare_environments, require_environment, ENVIRONMENT_FIELDS, REFERENCE_CONTRACT,
)
from evaluation.protocols.postquant_video_worker import weighted_result
from evaluation.runners import run_postquant_static as runner
from evaluation.audits import export_postquant_static as export
from evaluation.audits import export_run_audit as old_audit


def population():
    return [dict(index=i, category_identity=str(i % 2), question_identity=f'q{i:03}',
        video_identity=f'v{i // 3:03}', original_visual_tokens=10 + i,
        correct=(i // 2) % 2, model_seconds=1. + i / 100) for i in range(90)]


def sample_packet(repo):
    output = repo / 'experiments/example/outputs/postquant'
    run = output / 'full'
    policy = dict(image_pilot=dict(suites=dict(ai2d=dict(count=1))), fastv_score_layer=1)
    parent = dict(status='passed', model_identity={'weights': 'a' * 64}, source_identity={})
    parent_file = repo / 'gate.json'
    parent_file.write_text(json.dumps(parent))
    frozen = dict(kind=protocol.RUN_CONTRACT, suites=['ai2d'], policy=policy,
        source_identity={}, model_identity=parent['model_identity'], parent_source_identity={},
        parent_gate_sha256=old_audit.sha(parent_file), videos={})
    protocol.pin(run / 'protocol.json', frozen)
    protocol.pin(run / 'qat_w8/model_provenance.json', dict(weights_sha256='a' * 64))
    protocol.pin(run / 'datasets/ai2d.json', dict(count=1, sample_identity='b' * 64))
    protocol.pin(output / 'preparation.json', dict(gate_job=dict(parent_gate=str(parent_file))))
    for method in ('baseline', 'fastv'):
        folder = run / protocol.cell_id('ai2d', method)
        attempt = folder / 'attempt_001'
        attempt.mkdir(parents=True)
        job = dict(run_contract=protocol.RUN_CONTRACT, policy=policy, suite='ai2d', method=method,
            w8_runtime='packed', model='qat_w8', model_identity=frozen['model_identity'],
            parent_gate_sha256=frozen['parent_gate_sha256'], source_identity={},
            protocol_identity=protocol.digest(frozen))
        n, text, kept = 4, 2, 4 if method == 'baseline' else 2
        layers = [n] * 2 + [kept] * 26
        telemetry = dict(index=0, original_input_visual_tokens=n, input_visual_tokens=kept,
            input_text_tokens=text, output_text_tokens=2, fused_w8_calls=392, fused_int4_calls=0,
            decoder_layer_visual_tokens=layers, max_new_tokens=256,
            model_seconds=1., generated_token_ids=[992345], raw='PRIVATE_SENTINEL', gold=12345,
            selected_positions=pack_indices([0, 1, 2, 5] if method == 'fastv' else list(range(6)), 6))
        summary = dict(model_seconds=dict(mean=1., total=1., max=1.),
            fixed_output_profile=dict(mean_seconds=1.))
        validated = dict(count=1, score_percent=100., output_cutoffs=0, telemetry=summary)
        for name, value in [('job.json', job), ('runtime.json', dict(runtime='packed')),
                            ('exit.json', dict(returncode=0)), ('validated.json', validated)]:
            protocol.pin(attempt / name, value)
        (attempt / 'telemetry.jsonl').write_text(json.dumps(telemetry) + '\n')
        marker = dict(validated, attempt=attempt.name,
            sha256={p.name: old_audit.sha(p) for p in attempt.iterdir()})
        protocol.pin(folder / 'COMPLETE.json', marker)
    return output, frozen


def gate_fixture():
    """Minimal complete numeric receipt, used only to inject missing evidence."""
    frozen = dict(parent_gate_sha256='a' * 64, model_identity={}, parent_source_identity={},
        source_identity={}, policy=dict(w8_precision_policy={'allow_fp16': False}))
    fixtures = [dict(suite='tempcompass', question_identity=str(i), sampling_identity=str(i),
                     decoder_input_tokens=15) for i in range(6)]
    reference = dict(contract=REFERENCE_CONTRACT, passed=True, global_selected_ids_exact=True, features=[{'passed': True}] * 6,
        feature_coverage=dict(actual=6, expected=6, required=6, passed=True),
        baseline_greedy_exact=True, fastv_r050_greedy_exact=True,
        reference_selected_positions=pack_indices(list(range(10)), 15),
        selection_coverage=dict(actual=10, expected=10, symmetric_difference=0, missing_text_tokens=0),
        cross_shape_diagnostics=dict(blocking=False, global_selected_ids_exact=False,
            baseline_replay=[{'passed': False}] * 8, fastv_r050_replay=[{'passed': False}] * 8),
        baseline_replay=[{'passed': True}] * 8, fastv_r050_replay=[{'passed': True}] * 8)
    for name in ('baseline', 'fastv_r050'):
        prompts = [15] * 2 + [15 if name == 'baseline' else 10] * 26
        reference[name + '_reference_execution'] = dict(prompt_tokens_by_layer=prompts,
            query_shapes_by_layer=[[n, *([1] * 7)] for n in prompts], score_layer=1,
            prefill_chunk_tokens=512, generated_prefix_tokens=7, dynamic_cache_used=False,
            prefill_final_norm_rows=15 if name == 'baseline' else 1)
    calls = [dict(input_shape=[1, n, 128], weight_reconstruction={'passed': True},
                  packed_vs_fp32={'passed': True}) for n in (512, 17, 1)]
    report = dict(kind='bounded_w8_video_adapter_gate', contract=VIDEO_CONTRACT, status='passed',
        quality_status='not_evaluated', deployment_validated=False,
        parent_gate_sha256=frozen['parent_gate_sha256'], model_identity={}, parent_source_identity={},
        source_identity={}, precision_policy=frozen['policy']['w8_precision_policy'], execution=EXECUTION,
        fixture_manifest_sha256='manifest', checks=dict(small_independent_reference=reference,
            arithmetic_shapes=dict(status='passed', checked_modules=196,
                real_linear_checks={str(i): calls for i in range(196)})), fixtures=[], profile=[])
    for i, fixture in enumerate(fixtures):
        case = dict(index=i, **{k: fixture[k] for k in ('suite', 'question_identity', 'sampling_identity')},
                    no_pruning=dict(passed=True, greedy_exact=True, logits=[{'passed': True}] * 8), paths={})
        for name in ('baseline', 'fastv_r100', 'fastv_r050'):
            keep = 5 if name == 'fastv_r050' else 10
            layers = [10] * 2 + [keep] * 26
            case['paths'][name] = dict(original_input_visual_tokens=10, input_text_tokens=5,
                input_visual_tokens=keep, fused_w8_calls=196, output_text_tokens=8,
                decoder_layer_visual_tokens=layers, selection_calls=int(keep == 5),
                selected_positions=pack_indices(list(range(5 + keep)), 15),
                selected_visual_ids=pack_indices(list(range(keep)), 10),
                cache_lengths_by_step=[[5 + n + step for n in layers] for step in range(8)])
        report['fixtures'].append(case)
    for i in (0, 2):
        measured = {m: dict(fused_w8_calls=196, output_text_tokens=32, model_seconds=seconds)
                    for m, seconds in [('baseline', 2.), ('fastv', 1.)]}
        report['profile'].append(dict(fixture_index=i, warmups=measured,
            repeats={m: [r] * 3 for m, r in measured.items()}, paired_speedups=[2.] * 3,
            median_speedup=2., minimum_speedup=2., maximum_speedup=2.))
    return report, frozen, fixtures


def video_packet(repo):
    output = repo / 'experiments/example/outputs/video'
    run = output / 'full'
    report, frozen, fixtures = gate_fixture()
    env = dict(gpu='test_cpu_fixture', capability=[8, 0], torch='test', cuda='test', transformers='5.9.0', triton='test')
    parent = dict(status='passed', model_identity={}, source_identity={}, environment=env)
    parent_file = repo / 'gate.json'
    protocol.pin(parent_file, parent)
    frozen.update(kind=protocol.RUN_CONTRACT, suites=['tempcompass'],
        parent_gate_sha256=old_audit.sha(parent_file),
        videos=dict(tempcompass=dict(selected=[dict(index=0, question_identity='d' * 64, expansion_weight=1.)],
            population_count=1, subset_identity='b' * 64)), video_prompt_hashes=dict(tempcompass=['c' * 64]))
    frozen['policy']['fastv_score_layer'] = 1
    protocol.pin(run / 'protocol.json', frozen)
    protocol.pin(run / 'qat_w8/model_provenance.json', {})
    protocol.pin(run / 'datasets/tempcompass.json', {})
    protocol.pin(output / 'preparation.json', dict(gate_job=dict(parent_gate=str(parent_file), fixtures=fixtures)))
    report.update(parent_gate_sha256=frozen['parent_gate_sha256'], environment=env,
        fixture_manifest_sha256=protocol.digest(fixtures))
    gate = output / 'video_gate/attempt_001'
    for name, value in [('report.json', report), ('job.json', {}), ('exit.json', dict(returncode=0))]:
        protocol.pin(gate / name, value)
    protocol.pin(gate.parent / 'COMPLETE.json', dict(attempt=gate.name,
        sha256={p.name: old_audit.sha(p) for p in gate.iterdir()}))
    for method in ('baseline', 'fastv'):
        folder = run / protocol.cell_id('tempcompass', method)
        attempt = folder / 'attempt_001'
        job = dict(run_contract=protocol.RUN_CONTRACT, policy=frozen['policy'], suite='tempcompass', method=method,
            retention=1. if method == 'baseline' else .5, w8_runtime='packed', model='qat_w8',
            model_identity={}, source_identity={}, parent_gate_sha256=frozen['parent_gate_sha256'],
            protocol_identity=protocol.digest(frozen), video_manifest=frozen['videos']['tempcompass'],
            video_prompt_hashes=frozen['video_prompt_hashes']['tempcompass'])
        keep = 10 if method == 'baseline' else 5
        layer = [10] * 2 + [keep] * 26
        cache = [n + 6 for n in layer]
        row = dict(index=0, question_identity='d' * 64, original_input_visual_tokens=10,
            input_text_tokens=5, input_visual_tokens=keep, output_text_tokens=2, max_new_tokens=256,
            fused_w8_calls=196, decoder_layer_visual_tokens=layer, model_seconds=2., request_seconds=3.,
            video_adaptation=dict(output_reserve=256, decoder_token_cap=131072,
                adaptive_baseline_visual_tokens=10, temporal_groups=2), baseline_sampling_identity='f' * 64,
            final_kv_tokens_by_layer=cache, final_kv_bytes_by_layer=[n * 4096 for n in cache],
            final_kv_bytes=sum(cache) * 4096, video_contract=VIDEO_CONTRACT, selection_calls=1,
            selected_positions=pack_indices(list(range(5 + keep)), 15),
            selected_visual_ids=pack_indices(list(range(keep)), 10),
            cache_lengths_by_step=[[n + 5 + step for n in layer] for step in range(2)],
            retained_visual_tokens_by_temporal_group=[keep, 0])
        validated = dict(count=1, score_percent=100., output_cutoffs=0,
            population_estimates=dict(subset_identity='b' * 64, weighted_estimated_accuracy_percent=100.,
                projected_model_seconds=2., projected_request_seconds=3.),
            telemetry=dict(model_seconds=dict(total=2.), fixed_output_profile=dict(mean_seconds=1.)))
        for name, value in [('job.json', job), ('validated.json', validated), ('runtime.json', {}), ('exit.json', dict(returncode=0))]:
            protocol.pin(attempt / name, value)
        (attempt / 'telemetry.jsonl').write_text(json.dumps(row) + '\n')
        (attempt / 'scoring_numeric.jsonl').write_text(json.dumps(dict(index=0, source_index=0,
            question_identity='d' * 64, expansion_weight=1., correct=1.)) + '\n')
        protocol.pin(folder / 'COMPLETE.json', dict(validated, attempt=attempt.name,
            sha256={p.name: old_audit.sha(p) for p in attempt.iterdir()}))
    return output


class StaticPacketTests(unittest.TestCase):
    def test_environment_contract_accepts_live_tuple_and_saved_json_list_only(self):
        spec = protocol.read(runner.DEFAULT)
        saved = protocol.read(runner.ROOT / spec['review_bundle'] / 'gate.json')['environment']
        live = dict(saved, capability=tuple(saved['capability']))
        self.assertNotEqual(live['capability'], saved['capability'])
        self.assertEqual(require_environment(live, saved)['status'], 'passed')
        self.assertEqual(require_environment(json.loads(json.dumps(live)), saved)['status'], 'passed')
        for name in ENVIRONMENT_FIELDS:
            changed = dict(live)
            changed[name] = [7, 0] if name == 'capability' else 'different'
            comparison = compare_environments(changed, saved)
            self.assertEqual(comparison['status'], 'failed')
            self.assertFalse(comparison['matches'][name])
            with self.assertRaisesRegex(ValueError, name + ': expected='):
                require_environment(changed, saved)
            missing = {k: v for k, v in live.items() if k != name}
            with self.assertRaises(ValueError):
                require_environment(missing, saved)
        for invalid in (None, [], [8], [8, 0, 0], '8,0', [8., 0], [True, 0], [-1, 0]):
            with self.assertRaises(ValueError):
                require_environment(dict(live, capability=invalid), dict(saved, capability=invalid))

    def test_gate_initialization_records_environment_before_fixture_work(self):
        import torch
        from types import SimpleNamespace
        from transformers import AutoProcessor
        from evaluation.tests import check_video_fastv_w8 as gate_worker, check_fastv_w8 as parent_worker
        from evaluation.protocols import qat_w8_runtime, postquant_video_worker
        spec = protocol.read(runner.DEFAULT)
        parent = protocol.read(runner.ROOT / spec['review_bundle'] / 'gate.json')
        for mismatch in (False, True):
            with tempfile.TemporaryDirectory() as directory, torch.enable_grad():
                attempt = Path(directory)
                parent_path = attempt / 'parent.json'
                protocol.pin(parent_path, parent)
                protocol.pin(attempt / 'job.json', dict(source_identity={}, parent_gate=str(parent_path),
                    parent_gate_sha256=old_audit.sha(parent_path), model_path='simulated', fixtures=[]))
                actual = dict(parent['environment'], capability=tuple(parent['environment']['capability']))
                if mismatch:
                    actual['gpu'] = 'different GPU'
                with patch.object(gate_worker, 'code_identity', return_value={}), \
                        patch.object(qat_w8_runtime, 'validate_w8_gate'), \
                        patch.object(qat_w8_runtime, 'load_w8', return_value=(SimpleNamespace(), {})), \
                        patch.object(postquant_video_worker, 'configure_tasks', return_value=SimpleNamespace(source_check=lambda: None)), \
                        patch.object(parent_worker, 'environment', return_value=actual), \
                        patch.object(AutoProcessor, 'from_pretrained', side_effect=RuntimeError('STOP_AFTER_ENVIRONMENT_CHECK')) as processor:
                    if mismatch:
                        with self.assertRaisesRegex(ValueError, 'gpu: expected='):
                            gate_worker.run(attempt / 'job.json')
                        processor.assert_not_called()
                    else:
                        with self.assertRaisesRegex(RuntimeError, 'STOP_AFTER_ENVIRONMENT_CHECK'):
                            gate_worker.run(attempt / 'job.json')
                        processor.assert_called_once()
                report = protocol.read(attempt / 'report.json')
                self.assertEqual(report['checks']['environment']['status'], 'failed' if mismatch else 'passed')
                self.assertEqual(report['checks']['environment']['matches']['gpu'], not mismatch)
                self.assertEqual(report['fixtures'], [])
                self.assertEqual(report['status'], 'failed')  # Synthetic interruption is never promoted.

    def test_environment_contract_rejects_real_change_in_completion_and_export(self):
        with tempfile.TemporaryDirectory() as directory:
            repo = Path(directory)
            output = video_packet(repo)
            frozen = protocol.read(output / 'full/protocol.json')
            self.assertIsNotNone(runner.checked_video_gate(output, frozen))
            path = output / 'video_gate/attempt_001/report.json'
            report = protocol.read(path)
            report['environment']['capability'] = [7, 0]
            path.write_text(json.dumps(report))
            marker_path = output / 'video_gate/COMPLETE.json'
            marker = protocol.read(marker_path)
            marker['sha256']['report.json'] = old_audit.sha(path)
            marker_path.write_text(json.dumps(marker))
            with self.assertRaisesRegex(ValueError, 'capability: expected='):
                runner.checked_video_gate(output, frozen)
            with self.assertRaisesRegex(ValueError, 'capability: expected='):
                export.export_packet(output, repo=repo)

    def test_policy_composition_uses_real_image_only_review_and_rejects_incomplete_settings(self):
        spec = protocol.read(runner.DEFAULT)
        reviewed = protocol.read(runner.ROOT / spec['review_bundle'] / 'protocol.json')['policy']
        self.assertNotIn('video_fps', reviewed)
        original = copy.deepcopy(reviewed)
        policy = protocol.build_policy(reviewed, {'suites': {}}, 'a' * 64, spec)
        self.assertEqual(policy['video_fps'], 2)
        self.assertEqual(policy['methods'], ['baseline', 'fastv'])
        self.assertEqual(reviewed, original)
        for key in ('video_fps', 'max_new_tokens', 'profile_tokens'):
            broken = dict(spec)
            del broken[key]
            with self.assertRaisesRegex(ValueError, key):
                protocol.build_policy(reviewed, {}, 'a' * 64, broken)
        with self.assertRaisesRegex(ValueError, 'video_fps'):
            protocol.build_policy(reviewed, {}, 'a' * 64, dict(spec, video_fps=3))
        with self.assertRaisesRegex(ValueError, 'image_max_pixels'):
            protocol.build_policy({k: v for k, v in reviewed.items() if k != 'image_max_pixels'}, {}, 'a' * 64, spec)

    def test_prepare_reaches_geometry_and_frozen_jobs_with_complete_video_policy(self):
        """Exercise actual prepare + geometry + input adapter; simulate assets only."""
        from contextlib import ExitStack, nullcontext
        from types import SimpleNamespace
        from transformers import AutoProcessor
        from evaluation.protocols import postquant_video_worker as worker, video_protocol, qat_w8_runtime
        from evaluation.protocols.video_memory_runtime import adaptive_video_inputs
        from evaluation.runners import run_token_reduction_matrix as matrix
        spec = protocol.read(runner.DEFAULT)
        reviewed = protocol.read(runner.ROOT / spec['review_bundle'] / 'protocol.json')
        images = dict(max_scored_requests=14, suites={s: dict(count=1, excluded_rows=0,
            source_count=1, source_identity='a' * 64) for s in protocol.IMAGE_SUITES})
        videos = {s: dict(ready_for_adapter_gated_measurement=True, selected=[dict(index=0)],
            subset_identity='b' * 64) for s in protocol.VIDEO_SUITES}
        fixture_suites = ['tempcompass', 'videomme', 'videomme', *protocol.VIDEO_SUITES[2:]]
        def row(suite):
            return dict(id='q', video_id='v', asset=suite, prompt='question')
        def probe(path, policy, processor):
            self.assertEqual(policy, dict(fps=2, longest_side=0))
            frames = 6000 if str(path) == 'videommmu_adaptation' else 120
            return dict(source_height=720, source_width=1280, source_frames=frames * 12,
                source_fps=24., sampled_frames=frames, frame_indices=list(range(0, frames * 12, 12)),
                duration_seconds=frames / 2)
        counts = lambda processor, item, meta: dict(input_text_tokens=14,
            input_visual_tokens=meta['visual_tokens'], input_tokens=14 + meta['visual_tokens'])
        processor = SimpleNamespace(video_processor=SimpleNamespace(patch_size=16, merge_size=2, temporal_patch_size=2))
        with tempfile.TemporaryDirectory() as directory, ExitStack() as stack:
            root = Path(directory)
            model = root / 'model'
            protocol.pin(model / 'config.json', dict(text_config=dict(num_hidden_layers=28, num_key_value_heads=8, head_dim=128)))
            gate = root / 'gate.json'
            protocol.pin(gate, dict(model_identity={}, source_identity={}))
            protocol.pin(root / spec['review_bundle'] / 'protocol.json', reviewed)
            protocol.pin(root / spec['review_receipt'], dict(proposed_adapter_fixtures=[dict(suite=s,
                index=0, question_identity=protocol.digest('q'), video_identity=protocol.digest('v')) for s in fixture_suites]))
            exp = SimpleNamespace(paths={'qat_w8': model}, provenance=lambda name: {}, validate_export=lambda name: None)
            lmms = SimpleNamespace(source_check=lambda: None, environment=lambda: reviewed['environment'])
            for target, name, options in (
                (runner, 'ROOT', dict(new=root)),
                (matrix, 'Experiment', dict(return_value=exp)),
                (matrix, 'dataset_fingerprint', dict(return_value={})),
                (matrix, 'load_video', dict(side_effect=lambda suite, limit: ([row(suite)], {}))),
                (qat_w8_runtime, 'validate_w8_gate', dict(return_value=None)),
                (protocol, 'prepare_videos', dict(return_value=videos)),
                (protocol, 'full_image_manifests', dict(return_value=images)),
                (protocol, 'code_identity', dict(return_value={})),
                (worker, 'configure_tasks', dict(return_value=lmms)),
                (worker, 'resolved_rows', dict(side_effect=lambda suite, manifest: ([row(suite)], {}))),
                (worker, 'rendered_rows', dict(side_effect=lambda suite, rows, policy: (rows, []))),
                (worker, 'preflight_harness', dict(return_value=dict(status='passed', inference_executed=False))),
                (video_protocol, 'local_video', dict(side_effect=lambda asset: nullcontext(asset))),
                (video_protocol, 'probe', dict(side_effect=probe)),
                (video_protocol, 'input_counts', dict(side_effect=counts)),
                (video_protocol, 'build_inputs', dict(side_effect=lambda proc, item, path, meta: ({}, counts(proc, item, meta)))),
                (AutoProcessor, 'from_pretrained', dict(return_value=processor)),
            ):
                stack.enter_context(patch.object(target, name, **options))
            output, frozen, _ = runner.prepare(spec, protocol.IMAGE_SUITES + protocol.VIDEO_SUITES, gate, False, '0')
            preparation = protocol.read(output / 'preparation.json')['gate_job']
            self.assertEqual(preparation['policy']['video_fps'], 2)
            self.assertEqual(preparation['policy'], frozen['policy'])
            self.assertEqual(protocol.read(output / 'full/protocol.json'), frozen)
            self.assertEqual(len(preparation['fixtures']), 6)
            self.assertEqual(len(list((output / 'full/datasets').glob('*.json'))), 13)
            for fixture in preparation['fixtures']:
                actual, sampling = adaptive_video_inputs(processor, fixture['row'], fixture['row']['asset'],
                    frozen['policy'], 'baseline', 1., 131072)
                self.assertEqual(protocol.digest(sampling), fixture['sampling_identity'])
                self.assertEqual(sampling['visual_tokens'] + 14, fixture['decoder_input_tokens'])
                _, pruned = adaptive_video_inputs(processor, fixture['row'], fixture['row']['asset'],
                    frozen['policy'], 'fastv', .5, 131072)
                self.assertEqual(sampling['frame_indices'], pruned['frame_indices'])
                self.assertEqual(sampling['grid'], pruned['grid'])
                self.assertLessEqual(fixture['decoder_input_tokens'] + 256, 131072)
                self.assertEqual(actual['_video_adaptation']['output_reserve'], 256)

    def test_cpu_harness_preflight_checks_actual_requests_before_model_execution(self):
        from contextlib import nullcontext
        from types import ModuleType, SimpleNamespace
        from evaluation.protocols import postquant_video_worker as worker
        from evaluation.runners.run_lmms_matrix import validate_result
        modules = {name: ModuleType(name) for name in
            ('lmms_eval', 'lmms_eval.api', 'lmms_eval.api.model', 'lmms_eval.tasks')}
        modules['lmms_eval.api.model'].lmms = object
        modules['lmms_eval.tasks'].TaskManager = lambda **kwargs: None
        task = 'tempcompass_multi_choice'
        def evaluate(model, **kwargs):
            replies = model.generate_until([SimpleNamespace(args=('question', {}, None, 0, task, 'test'))])
            self.assertEqual(replies, ['A'])
            sample = dict(doc_id=0, doc_hash='hash', target='B', resps=replies, avg_accuracy=dict(rating=0))
            return dict(results={task: {'avg_accuracy,none': 0.}},
                **{'n-samples': {task: dict(original=1, effective=1)}}, config=dict(limit=None), samples={task: [sample]})
        modules['lmms_eval'].evaluator = SimpleNamespace(simple_evaluate=evaluate)
        lmms = SimpleNamespace(video_no_network=nullcontext, video_task=lambda *args: None,
            VIDEO_TASKS=dict(tempcompass=(task, '', 'avg_accuracy,none', 1)), validate_result=validate_result)
        with patch.dict(sys.modules, modules), patch.object(worker, 'configure_tasks', return_value=lmms):
            result = worker.preflight_harness('tempcompass', [{}], [protocol.digest('question')], {})
            self.assertFalse(result['inference_executed'])
            self.assertTrue(result['synthetic_response_nonempty'])
            self.assertEqual(result['requests'], 1)
            self.assertEqual(result['sample_identity'], protocol.digest([(0, 'hash', 'B')]))
            with self.assertRaisesRegex(ValueError, 'prompt'):
                worker.preflight_harness('tempcompass', [{}], [protocol.digest('different')], {})

    def test_pinned_videommmu_parser_preflight_and_invalid_score_guard(self):
        """Run real pinned open/perception parser+aggregate, without module imports.

        The harness API is simulated; no pinned parser or scorer is replaced.
        Set VIDEOMMMU_TEST_SOURCE to the exact source when the checkout is absent.
        """
        import ast
        import os
        import re
        from collections import defaultdict
        from contextlib import nullcontext, redirect_stdout
        import io
        from types import ModuleType, SimpleNamespace
        from evaluation.protocols import postquant_video_worker as worker, video_representative as video
        from evaluation.runners.run_lmms_matrix import SOURCE, validate_result
        path = Path(os.environ.get('VIDEOMMMU_TEST_SOURCE', SOURCE / 'lmms_eval/tasks/videommmu/utils.py'))
        if not path.is_file():
            self.skipTest('Requires exact pinned Video-MMMU source; set VIDEOMMMU_TEST_SOURCE')
        self.assertEqual(old_audit.sha(path), video.VIDEOMMMU_SHA256)
        names = {'videommmu_process_results', 'extract_subset_name', 'videommmu_aggregate_results',
            'calculate_ins_level_acc', 'eval_multi_choice', 'eval_open', 'evaluate_videommmu',
            'extract_numbers', 'check_is_number', 'normalize_str', 'parse_open_response'}
        nodes = [n for n in ast.parse(path.read_text()).body if
            (isinstance(n, ast.FunctionDef) and n.name in names) or
            (isinstance(n, ast.Assign) and any(isinstance(t, ast.Name) and t.id == 'DOMAIN_CAT2SUB_CAT' for t in n.targets))]
        self.assertEqual({n.name for n in nodes if isinstance(n, ast.FunctionDef)}, names)
        native = dict(re=re, defaultdict=defaultdict)
        exec(compile(ast.Module(body=nodes, type_ignores=[]), str(path), 'exec'), native)
        docs = [dict(id=f'test_Math_{i}', question_type=kind, answer='A')
                for i, kind in enumerate(('perception', 'open'))]
        invalid = native['videommmu_process_results'](docs[0], [''])
        self.assertEqual(invalid['mmmu_acc']['parsed_pred'], 'API Error')
        helpers = video.load_videommmu_scorers(path)
        with self.assertRaisesRegex(ValueError, r'doc IDs \[0\]'):
            worker.weighted_result('videommmu_perception', [dict(doc_id=0, **invalid)],
                [dict(expansion_weight=1.)], 1, helpers)
        modules = {n: ModuleType(n) for n in ('lmms_eval', 'lmms_eval.api', 'lmms_eval.api.model', 'lmms_eval.tasks')}
        modules['lmms_eval.api.model'].lmms = object
        modules['lmms_eval.tasks'].TaskManager = lambda **kwargs: None
        for suite in protocol.VIDEO_SUITES[2:]:
            task = 'video_mmmu_' + suite.split('_', 1)[1]
            def evaluate(model, **kwargs):
                replies = model.generate_until([SimpleNamespace(args=('question', {}, None, i, task, 'test')) for i in range(2)])
                samples = [dict(doc_id=i, doc_hash=str(i), target=d['answer'], resps=[reply],
                               **native['videommmu_process_results'](d, [reply]))
                           for i, (d, reply) in enumerate(zip(docs, replies, strict=True))]
                self.assertTrue(all(r['mmmu_acc']['parsed_pred'] != 'API Error' for r in samples))
                score = native['videommmu_aggregate_results']([s['mmmu_acc'] for s in samples])
                self.assertEqual(score, .5)
                return dict(results={task: {'mmmu_acc,none': score}}, config=dict(limit=None),
                    **{'n-samples': {task: dict(original=2, effective=2)}}, samples={task: samples})
            modules['lmms_eval'].evaluator = SimpleNamespace(simple_evaluate=evaluate)
            lmms = SimpleNamespace(video_no_network=nullcontext, video_task=lambda *args: None, SOURCE=path.parent,
                VIDEO_TASKS={suite: (task, '', 'mmmu_acc,none', 100)}, validate_result=validate_result)
            with patch.dict(sys.modules, modules), patch.object(worker, 'configure_tasks', return_value=lmms), \
                    patch.object(video, 'load_videommmu_scorers', return_value=helpers), redirect_stdout(io.StringIO()):
                result = worker.preflight_harness(suite, docs, [protocol.digest('question')] * 2, {})
            self.assertEqual(result['requests'], 2)
            self.assertTrue(result['scalar_aggregate_consistent'])

    def test_video_export_requires_gate_and_recomputes_weighted_numeric_scores(self):
        with tempfile.TemporaryDirectory() as directory:
            repo = Path(directory)
            output = video_packet(repo)
            destination = export.export_packet(output, repo=repo)
            self.assertGreater(export.verify_packet(destination), 15)
            shard = next(destination.glob('qat_w8/tempcompass/fastv_r050/*.gz'))
            self.assertEqual(json.loads(gzip.decompress(shard.read_bytes()).splitlines()[0])['correct'], 1.)
            # Missing adapter proof must not be promoted to a complete run.
            (output / 'video_gate/COMPLETE.json').unlink()
            with self.assertRaisesRegex(ValueError, 'passed adapter gate'):
                export.export_packet(output, repo=repo)

    def test_gate_pass_string_cannot_hide_missing_or_inconsistent_numerics(self):
        report, frozen, fixtures = gate_fixture()
        validate_gate_report(report, frozen, fixtures, 'manifest')
        for mutation in (
            lambda r: r['checks']['arithmetic_shapes']['real_linear_checks'].update({'0': []}),
            lambda r: r['checks']['small_independent_reference'].update(baseline_replay=[]),
            lambda r: r['checks']['small_independent_reference']['features'].pop(),
            lambda r: r['checks']['small_independent_reference'].pop('feature_coverage'),
            lambda r: r['checks']['small_independent_reference'].pop('contract'),
            lambda r: r['checks']['small_independent_reference'].update(global_selected_ids_exact=False),
            lambda r: r['checks']['small_independent_reference']['baseline_replay'][0].update(passed=False),
            lambda r: r['checks']['small_independent_reference'].update(baseline_greedy_exact=False),
            lambda r: r['checks']['small_independent_reference']['baseline_reference_execution'].update(dynamic_cache_used=True),
            lambda r: r['checks']['small_independent_reference']['baseline_reference_execution'].update(prefill_final_norm_rows=1),
            lambda r: r['checks']['small_independent_reference']['fastv_r050_reference_execution']['query_shapes_by_layer'][2].pop(),
            lambda r: r['checks']['small_independent_reference'].update(
                reference_selected_positions=pack_indices([*range(9), 14], 15)),
            lambda r: r['checks']['small_independent_reference']['cross_shape_diagnostics'].update(baseline_replay=[]),
            lambda r: r['fixtures'][3]['paths']['fastv_r050'].update(selection_calls=2),
            lambda r: r['fixtures'][4]['paths']['fastv_r050']['cache_lengths_by_step'].pop(),
            lambda r: r['profile'][1].update(median_speedup=100.),
            lambda r: r.update(parent_source_identity={'wrong': 'source'}),
            lambda r: r['profile'][0]['repeats']['baseline'].pop(),
        ):
            changed = copy.deepcopy(report)
            mutation(changed)
            with self.assertRaises(ValueError):
                validate_gate_report(changed, frozen, fixtures, 'manifest')

    def test_question_sampling_is_metadata_only_and_weighted(self):
        rows = population()
        selected, strata = protocol.question_subset(rows, 45)
        altered = [dict(r, correct=1 - r['correct'], model_seconds=10000.) for r in rows]
        self.assertEqual((selected, strata), protocol.question_subset(altered, 45))
        self.assertEqual(len(selected), 45)
        self.assertTrue(all(item['expansion_weight'] * item['inclusion_probability'] == 1 for item in selected))
        intervals = protocol.design_intervals(rows, selected)
        self.assertGreater(intervals['correct']['variance'], 0)
        census, _ = protocol.question_subset(rows, 90)
        self.assertAlmostEqual(protocol.design_intervals(rows, census)['correct']['variance'], 0)

    def test_revised_real_numeric_backtests_pass_without_changing_originals(self):
        spec_path = runner.DEFAULT
        spec = protocol.read(spec_path)
        source = runner.ROOT / spec['review_bundle'] / 'video_cpu_preparation.json'
        before = old_audit.sha(source)
        original = protocol.prepare_videos(runner.ROOT, spec, original_only=True)
        revised = protocol.prepare_videos(runner.ROOT, spec)
        self.assertEqual(sum(r['backtest']['passed'] for r in original.values()), 2)
        self.assertTrue(all(r['backtest']['passed'] for r in revised.values()))
        self.assertEqual([len(revised[s]['selected']) for s in protocol.VIDEO_SUITES], [600, 100, 270, 285, 50])
        for suite in ('videomme', 'videommmu_adaptation'):
            self.assertEqual(original[suite]['selected'], revised[suite]['selected'])
        self.assertEqual(old_audit.sha(source), before)

    def test_weighted_accuracy_uses_probabilities_not_sample_mean(self):
        selected = [dict(expansion_weight=2.), dict(expansion_weight=8.)]
        samples = [dict(doc_id=0, avg_accuracy=dict(rating=1)), dict(doc_id=1, avg_accuracy=dict(rating=0))]
        values = weighted_result('tempcompass', samples, selected, 10, None)
        self.assertEqual(values['sample_accuracy_percent'], 50.)
        self.assertEqual(values['weighted_estimated_accuracy_percent'], 20.)
        samples[0]['avg_accuracy'] = {}
        with self.assertRaises(ValueError):
            weighted_result('tempcompass', samples, selected, 10, None)

    def test_completion_guards_no_retry_or_changed_binding(self):
        with tempfile.TemporaryDirectory() as directory:
            output, frozen = sample_packet(Path(directory))
            done = protocol.check_cell(output / 'full', 'ai2d', 'baseline', frozen)
            self.assertEqual(done['count'], 1)
            changed = copy.deepcopy(frozen)
            changed['model_identity'] = {'weights': 'c' * 64}
            with self.assertRaises(ValueError):
                protocol.check_cell(output / 'full', 'ai2d', 'baseline', changed)
            attempt = output / 'full' / protocol.cell_id('ai2d', 'baseline') / 'attempt_001'
            (attempt / 'runtime.json').write_text('{}')
            with self.assertRaises(ValueError):
                protocol.check_cell(output / 'full', 'ai2d', 'baseline', frozen)
            missing = output / 'full' / protocol.cell_id('mmstar', 'baseline') / 'attempt_failed'
            missing.mkdir(parents=True)
            with self.assertRaisesRegex(ValueError, 'retry'):
                protocol.check_cell(output / 'full', 'mmstar', 'baseline', frozen)

    def test_complete_export_keeps_all_numeric_rows_and_removes_content(self):
        with tempfile.TemporaryDirectory() as directory:
            repo = Path(directory)
            output, frozen = sample_packet(repo)
            before = {p: old_audit.sha(p) for p in output.rglob('*') if p.is_file()}
            destination = export.export_packet(output, repo=repo)
            self.assertGreater(export.verify_packet(destination), 10)
            rows = []
            for path in destination.rglob('*.jsonl.gz'):
                rows += [json.loads(line) for line in gzip.decompress(path.read_bytes()).splitlines()]
            self.assertEqual(len(rows), 2)
            for row in rows:
                self.assertNotIn('raw', row)
                self.assertNotIn('generated_token_ids', row)
                self.assertNotIn('gold', row)
                self.assertEqual(row['selected_positions']['encoding'], 'bitset_lsb0_base64_v1')
            self.assertEqual(json.loads((destination / 'audit.json').read_text())['status'], 'completed_matrix')
            self.assertEqual({p: old_audit.sha(p) for p in before}, before)
            shard = next(destination.rglob('*.jsonl.gz'))
            shard.write_bytes(b'tampered')
            with self.assertRaises(ValueError):
                export.verify_packet(destination)

    def test_partial_export_is_diagnostic_and_retains_available_numeric_records(self):
        with tempfile.TemporaryDirectory() as directory:
            repo = Path(directory)
            output, frozen = sample_packet(repo)
            folder = output / 'full' / protocol.cell_id('ai2d', 'fastv')
            (folder / 'COMPLETE.json').unlink()
            destination = export.export_packet(output, repo=repo)
            audit = json.loads((destination / 'audit.json').read_text())
            self.assertEqual(audit['status'], 'diagnostic_incomplete_packet')
            comparison = json.loads((destination / 'comparison.json').read_text())
            self.assertEqual(comparison['rows'][1]['available_numeric_records'], 1)
            self.assertFalse(audit['quality_pass'])

    def test_export_refuses_oversize_and_unrelated_parent_gate(self):
        with tempfile.TemporaryDirectory() as directory:
            repo = Path(directory)
            output, frozen = sample_packet(repo)
            with self.assertRaisesRegex(ValueError, 'size limit'):
                export.export_packet(output, repo=repo, max_total=1)
            (repo / 'gate.json').write_text('{}')
            with self.assertRaisesRegex(ValueError, 'gate bytes'):
                export.export_packet(output, repo=repo)

    def test_budget_run_requires_explicit_hours_without_gpu_or_assets(self):
        for value in (None, '0', '-1', 'nan', 'inf'):
            args = ['run'] + ([] if value is None else ['--budget-hours', value])
            with self.assertRaises(SystemExit), patch.object(runner, 'prepare', side_effect=AssertionError('asset access')):
                runner.main(args)

    def test_timeout_terminates_only_owned_process_group(self):
        with tempfile.TemporaryDirectory() as directory:
            with (Path(directory) / 'log').open('w') as log:
                with self.assertRaises(subprocess.TimeoutExpired):
                    runner.bounded_worker([sys.executable, '-c', 'import time; time.sleep(30)'],
                        dict(__import__('os').environ), log, .05)

    def test_budget_stop_dispatches_no_cell_and_expired_gate_starts_no_worker(self):
        with tempfile.TemporaryDirectory() as directory:
            output, frozen = sample_packet(Path(directory))
            with patch.object(protocol, 'check_cell', return_value=None), patch.object(runner, 'launch') as launch, \
                    patch.object(runner, 'summary'):
                self.assertFalse(runner.run_cells(output, frozen, None, '0', 0))
                launch.assert_not_called()
            with patch.object(runner, 'checked_video_gate', return_value=None), patch.object(runner, 'launch') as launch:
                with self.assertRaisesRegex(ValueError, 'budget'):
                    runner.gate_run(output, frozen, '0', 0)
                launch.assert_not_called()

    def test_standard_collector_routes_new_packets_and_verifies_transferred_bytes(self):
        with tempfile.TemporaryDirectory() as directory:
            repo = Path(directory)
            output, _ = sample_packet(repo)
            with patch.object(old_audit, 'ROOT', repo):
                old_audit.main([str(output), '--name', 'routed'])
            bundle = repo / 'reports/run_audits/routed'
            self.assertEqual(old_audit.verify(bundle), export.verify_packet(bundle))
            protocol.pin(output / 'smoke_1/protocol.json', {})
            protocol.pin(output / 'smoke_1/comparison.json', {})
            with self.assertRaisesRegex(ValueError, 'Multiple'):
                old_audit.resolve_run_folder(output)

    def test_source_changes_rejected_before_worker_imports_or_gpu(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'job.json'
            path.write_text(json.dumps(dict(run_contract=protocol.RUN_CONTRACT, source_identity={})))
            with patch.object(protocol, 'code_identity', return_value={'changed': 'a'}):
                with self.assertRaisesRegex(ValueError, 'source'):
                    runner.worker(path)


if __name__ == '__main__':
    unittest.main()
