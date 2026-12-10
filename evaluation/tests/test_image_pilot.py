"""Frozen population/scoring and paired accuracy/runtime checks; no GPU/assets."""
import copy
import json
from pathlib import Path
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from evaluation.protocols.image_pilot import (
    build_pilot, choose_subset, identity, mmbench_subset_metadata, select_rows, single_image_mmmu,
    run_paired_jobs, validate_execution)

ROOT = Path(__file__).resolve().parents[2]


class SubsetTests(unittest.TestCase):
    def test_frozen_seed_and_eligibility_and_original_order(self):
        source = [((i,), 'A') for i in range(100)]
        eligible = list(range(0, 100, 2))
        subset = choose_subset('scienceqa', source, eligible, 12, 42)
        self.assertEqual(subset, choose_subset('scienceqa', source, eligible, 12, 42))
        self.assertNotEqual(subset['indices'], choose_subset('scienceqa', source, eligible, 12, 43)['indices'])
        self.assertEqual(len(subset['indices']), 12)
        self.assertTrue(set(subset['indices']) <= set(eligible))
        self.assertEqual(subset['indices'], sorted(subset['indices']))
        self.assertEqual(subset['sample_identity'], identity(sorted([source[i] for i in subset['indices']], key=str)))

    def test_all_selected_mmbench_rotations_and_circular_score(self):
        source = [((i + rotation * 1_000_000,), 'A') for rotation in range(4) for i in range(8)]
        subset = choose_subset('mmbench', source, list(range(32)), 3, 42)
        self.assertEqual(subset['count'], 12)
        metadata = {key[0]: dict(answer='A', A='first', B='second', C='third', D='fourth') for key, _ in source}
        rows = [dict(index=source[i][0][0], gold='A', raw='A', correct=True,
                     unresolved=False, generation=None) for i in subset['indices']]
        # One wrong rotation must make the entire corresponding base incorrect.
        rows[0].update(raw='B', correct=False)
        selected = mmbench_subset_metadata(rows, metadata)
        self.assertEqual(len(selected), 12)
        from evaluation.protocols.local_scoring import corrected_summary
        evaluator = SimpleNamespace(prefetch_answer=lambda item: item['prediction'])
        with patch('evaluation.protocols.local_scoring.mmbench_evaluator', return_value=evaluator):
            score = corrected_summary('mmbench', rows, selected)
        self.assertAlmostEqual(score['primary_score'], 2 / 3)
        self.assertEqual(score['circular']['groups'], 3)
        with self.assertRaisesRegex(ValueError, 'Incomplete'):
            mmbench_subset_metadata(rows[:-1], metadata)

    def test_mmmu_image_references_match_single_image_contract(self):
        image = {'bytes': b'image'}
        cases = [
            ({'question': '<image 1> and <image 1>', 'image_1': image}, True),
            ({'question': '<IMAGE  2 >', 'image_1': image, 'image_2': image}, True),
            ({'question': '<image 1> <image 2>', 'image_1': image, 'image_2': image}, False),
            ({'question': '<image 01> <image 2>', 'image_1': image, 'image_2': image}, False),
            ({'question': '<image 2>', 'image_1': image, 'image_2': None}, True),
            ({'question': 'text', 'image_1': None}, False),
            ({'question': 'text', 'image_1': {'bytes': None, 'path': 'unusable'}}, False),
        ]
        for row, expected in cases:
            self.assertEqual(single_image_mmmu(row), expected, row)

    def test_rows_do_not_reindex_original_id_and_legacy_limit_still_works(self):
        rows = [dict(id=i) for i in range(9)]
        self.assertEqual(select_rows(SimpleNamespace(limit=0, subset_indices='[2, 8]'), rows), [rows[2], rows[8]])
        self.assertEqual(select_rows(SimpleNamespace(limit=3), rows), rows[:3])
        for value, limit in [('[1, 1]', 0), ('[8, 2]', 0), ('[-1]', 0), ('[9]', 0),
                             ('[true]', 0), ('[]', 0), ('[2]', 1), ('{}', 0)]:
            with self.assertRaises(ValueError):
                select_rows(SimpleNamespace(limit=limit, subset_indices=value), rows)

    def test_insufficient_population_and_bad_group_fail_before_run(self):
        source = [((1_000_001,), 'A')]
        for count in (0, 129, 2):
            with self.assertRaises(ValueError):
                choose_subset('mmstar', source, [0], count, 42)
        with self.assertRaisesRegex(ValueError, 'base rotation'):
            choose_subset('mmbench', source, [0], 1, 42)

    def test_real_parquet_eligibility_and_scienceqa_image_filter(self):
        import pyarrow as pa
        import pyarrow.parquet as pq
        suites = ['hallusionbench', 'scienceqa', 'mmmu']
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            hallusion = root / 'hallusion'
            hallusion.mkdir()
            pq.write_table(pa.Table.from_pylist([
                dict(image=None), dict(image={'bytes': b'image'}), dict(image=None)]), hallusion / 'part.parquet')
            mmmu = root / 'mmmu/subject'
            mmmu.mkdir(parents=True)
            pq.write_table(pa.Table.from_pylist([
                dict(question='<image 1> <image 2>', image_1={'bytes': b'a'}, image_2={'bytes': b'b'}),
                dict(question='<image 1>', image_1={'bytes': b'a'}, image_2=None),
                dict(question='text', image_1=None, image_2=None)]), mmmu / 'validation-000.parquet')
            problems = root / 'problems.json'
            problems.write_text(json.dumps({'0': {'image': None}, '1': {'image': 'image.png'}, '2': {'image': ''}}))
            args = dict(hallusionbench=SimpleNamespace(data_dir=hallusion),
                        mmmu=SimpleNamespace(data_dir=mmmu.parent), scienceqa=SimpleNamespace(problems=problems))
            source = [((str(i),), 'A') for i in range(3)]
            with patch('evaluation.runners.run_local_development.source_samples', return_value=source), \
                 patch('evaluation.runners.run_local_development.suite_args', side_effect=args.__getitem__), \
                 patch.dict('evaluation.audits.summarize_constrained_evals.EXPECTED', {s: 3 for s in suites}):
                pilot = build_pilot(1, 42, suites)
            self.assertEqual(pilot['max_scored_requests'], 6)
            for suite in suites:
                self.assertEqual(pilot['suites'][suite]['indices'], [1])


class ExecutionGuardTests(unittest.TestCase):
    def test_every_request_must_use_packed_w8_and_exact_layer_budgets(self):
        job = dict(w8_runtime='packed', method='fastv', policy=dict(fastv_score_layer=1))
        row = dict(original_input_visual_tokens=9, input_visual_tokens=4,
                   fused_w8_calls=196, decoder_layer_visual_tokens=[9, 9, 4, 4])
        validate_execution(job, [row])
        for bad in [dict(fused_w8_calls=0), dict(original_input_visual_tokens=0),
                    dict(input_visual_tokens=9), dict(decoder_layer_visual_tokens=[9, 4, 4, 4])]:
            with self.assertRaises(ValueError):
                validate_execution(job, [{**row, **bad}])
        control = {**row, 'input_visual_tokens': 9, 'decoder_layer_visual_tokens': [9] * 4}
        validate_execution({**job, 'method': 'baseline'}, [control])
        with self.assertRaises(ValueError):
            validate_execution({**job, 'method': 'baseline'}, [row])
        with self.assertRaises(ValueError):
            validate_execution({**job, 'w8_runtime': 'reference'}, [row])

    def test_failed_or_cutoff_arm_stops_later_gpu_dispatch(self):
        jobs = [dict(suite='mmstar', method=m) for m in ['baseline', 'fastv', 'later']]
        run = unittest.mock.Mock(side_effect=[None, 'failed', None])
        self.assertEqual(run_paired_jobs(jobs, run, lambda _: dict(output_cutoffs=0)), ['failed'])
        self.assertEqual(run.call_count, 2)
        run.reset_mock(side_effect=True)
        run.return_value = None
        self.assertTrue(run_paired_jobs(jobs, run, lambda _: dict(output_cutoffs=1)))
        self.assertEqual(run.call_count, 1)


class PilotPlanTests(unittest.TestCase):
    def command(self, *extra):
        return subprocess.run([sys.executable, str(ROOT / 'evaluation/runners/run_token_reduction_matrix.py'),
            'plan', '--experiment', str(ROOT / 'experiments/qat_w8a16_fastv_576_seed42/experiment.json'),
            '--models', 'qat_w8', '--suites', 'hallusionbench,mmbench,scienceqa,ai2d,mmmu,seedbench_img,mmstar',
            '--methods', 'fastv', '--retentions', '1,.5', '--fastv-score-layer', '1',
            '--w8-runtime', 'packed', '--attn', 'sdpa', '--image-pilot-samples', '32', *extra],
            capture_output=True, text=True)

    def test_bounded_plan_has_seven_paired_packed_controls(self):
        result = self.command()
        self.assertEqual(result.returncode, 0, result.stderr)
        plan = json.loads(result.stdout)
        self.assertEqual(plan['jobs'], 14)
        self.assertEqual(plan['configurations'], [['baseline', 1.], ['fastv', .5]])
        self.assertEqual(plan['pilot_max_scored_requests'], 640)
        self.assertEqual(plan['policy']['w8_runtime'], 'packed')
        self.assertFalse(plan['policy']['w8_precision_policy']['allow_fp16'])
        self.assertTrue(plan['output'].endswith('/pilot_32'))

    def test_pilot_cannot_silently_expand_or_drop_control(self):
        for extra in (['--smoke', '3'], ['--retentions', '.5'], ['--w8-runtime', 'reference'],
                      ['--methods', 'dynamic_fastv'], ['--allow-fp16'], ['--suites', 'mmstar'],
                      ['--image-pilot-samples', '0'], ['--image-pilot-samples', '129'],
                      ['--gpus', '0,1'], ['--profile-samples', '0'], ['--fastv-score-layer', '2'],
                      ['--attn', 'flash_attention_2']):
            self.assertNotEqual(self.command(*extra).returncode, 0, extra)


class PairedReportTests(unittest.TestCase):
    def test_validation_binds_source_membership_order_and_labels(self):
        from evaluation.runners import run_token_reduction_matrix as matrix
        source = [((i,), 'A') for i in range(8)]
        subset = choose_subset('mmstar', source, list(range(8)), 3, 42)
        rows = [dict(index=i, gold='A', raw='A', correct=True, error=None) for i in subset['indices']]
        with tempfile.TemporaryDirectory() as tmp, \
             patch.object(matrix, 'source_samples', return_value=source), \
             patch.object(matrix, 'metadata', return_value={}), patch.dict(matrix.EXPECTED, mmstar=8):
            attempt = Path(tmp)
            def validate(records):
                (attempt / 'results.json').write_text(json.dumps(dict(results=records)))
                return matrix.image_validation(attempt, 'mmstar', None, subset)
            done = validate(rows)
            self.assertEqual(done['sample_identity'], subset['sample_identity'])
            self.assertEqual(done['score_percent'], 100.)
            self.assertEqual(done['metric'], 'overall_accuracy_single_image_pilot')
            with self.assertRaisesRegex(ValueError, 'order'):
                validate(rows[::-1])
            with self.assertRaisesRegex(ValueError, 'population'):
                validate([{**r, 'gold': 'B'} for r in rows])
            source[0] = ((0,), 'changed')
            with self.assertRaisesRegex(ValueError, 'source identity'):
                validate(rows)

    def test_accuracy_delta_and_actual_and_fixed_runtime_ratios(self):
        from evaluation.runners import run_token_reduction_matrix as matrix
        def result(score, seconds, profile):
            keys = ('input_visual_tokens', 'input_text_tokens', 'output_text_tokens', 'model_seconds')
            t = {key: dict(mean=seconds if key == 'model_seconds' else 10.) for key in keys}
            t['fixed_output_profile'] = dict(mean_seconds=profile)
            return dict(score_percent=score, sample_identity='same', telemetry=t, output_cutoffs=0)
        baseline, pruned = result(80., 2., 4.), result(75., 3., 2.)
        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp)
            def completed(path):
                return copy.deepcopy(baseline if path.name == 'baseline_r100' else pruned)
            with patch.object(matrix, 'verified_completion', side_effect=completed):
                matrix.summary(output, ['qat_w8'], ['mmstar'], [('baseline', 1.), ('fastv', .5)])
            row = json.loads((output / 'comparison.json').read_text())['rows'][1]
            self.assertEqual(row['score_delta_pp'], -5.)
            self.assertAlmostEqual(row['actual_generation_speedup'], 2 / 3)
            self.assertEqual(row['fixed_output_speedup'], 2.)
            self.assertEqual(row['model_seconds_delta'], 1.)
            # A faster fixed profile must not hide worse actual generation.
            self.assertIn('0.667x', (output / 'comparison.md').read_text())
            pruned['sample_identity'] = 'different'
            with patch.object(matrix, 'verified_completion', side_effect=completed), self.assertRaisesRegex(ValueError, 'populations'):
                matrix.summary(output, ['qat_w8'], ['mmstar'], [('fastv', .5)])


if __name__ == '__main__':
    unittest.main()
