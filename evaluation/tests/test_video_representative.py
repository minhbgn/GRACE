"""Outcome-independent sampling, expansion, and strict reference gates."""
import copy
import json
import math
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from evaluation.protocols import video_representative as video


def population(videos=100, questions=3):
    return [dict(index=v * questions + q, question_identity=video.digest([v, q]),
                 video_identity=video.digest(v), category_identity=video.digest('category'),
                 original_visual_tokens=100 + v, model_seconds=2., request_seconds=3., correct=1)
            for v in range(videos) for q in range(questions)]


class SelectionTests(unittest.TestCase):
    def test_deterministic_cluster_selection_and_probabilities(self):
        rows = population()
        selected, strata = video.select(rows, 10)
        self.assertEqual((selected, strata), video.select(rows, 10))
        self.assertEqual(len(selected), 10)
        self.assertEqual(len({r['video_identity'] for r in selected}), 10)
        for row in selected:
            self.assertAlmostEqual(row['inclusion_probability'], 1 / 30)
            self.assertAlmostEqual(row['expansion_weight'], 30)
        self.assertEqual(sum(s['population_questions'] for s in strata), 300)
        changed = copy.deepcopy(rows)
        for index, row in enumerate(changed):
            row.update(correct=index % 2, model_seconds=1000 * (index + 1))
        self.assertEqual(selected, video.select(changed, 10)[0])

    def test_unequal_cluster_sizes_have_question_specific_weights(self):
        rows = []
        for v in range(20):
            for q in range(v % 3 + 1):
                rows.append(dict(index=len(rows), question_identity=video.digest([v, q]),
                    video_identity=video.digest(v), category_identity=video.digest('one'),
                    original_visual_tokens=100, model_seconds=1., correct=1))
        selected, strata = video.select(rows, 10)
        sizes = {row['video_identity']: sum(r['video_identity'] == row['video_identity'] for r in rows) for row in selected}
        for item in selected:
            group = next(s for s in strata if s['stratum_identity'] == item['stratum_identity'])
            expected = group['selected_videos'] / group['population_videos'] / sizes[item['video_identity']]
            self.assertAlmostEqual(item['inclusion_probability'], expected)

    def test_videomme_has_fifty_per_duration(self):
        rows = population(600)
        for index, row in enumerate(rows):
            row['category_identity'] = video.digest('short' if index < 900 else 'medium')
        selected, _ = video.manifest('videomme', rows)
        self.assertEqual(len(selected), 100)
        self.assertEqual(sum(r['index'] < 900 for r in selected), 50)
        self.assertEqual(len({r['video_identity'] for r in selected}), 100)
        self.assertTrue(all(math.isclose(r['expansion_weight'], 18) for r in selected))

    def test_bad_coverage_and_workload_rejected(self):
        rows = population(3)
        with self.assertRaises(ValueError):
            video.select(rows, 50)
        with self.assertRaises(ValueError):
            video.select(rows + rows[:1], 2)
        rows[0]['original_visual_tokens'] = float('nan')
        with self.assertRaises(ValueError):
            video.select(rows, 2)


class BacktestTests(unittest.TestCase):
    def test_known_constant_population_expansion_and_intervals(self):
        rows = population()
        selected, _ = video.select(rows, 10)
        fit = video.backtest(rows, selected, bootstrap=50)
        self.assertTrue(fit['passed'])
        self.assertEqual(fit['model_seconds']['recorded_total'], 600)
        self.assertEqual(fit['model_seconds']['projected_total'], 600)
        self.assertEqual(fit['model_seconds']['projected_total_ci95'], [600, 600])
        self.assertEqual(fit['correct']['projected_accuracy'], 1.)
        self.assertFalse(fit['fresh_w8_timing_validated'])

    def test_bad_accuracy_fit_is_retained_without_searching_another_seed(self):
        rows = population()
        selected, _ = video.select(rows, 10)
        chosen = {r['index'] for r in selected}
        for row in rows:
            row['correct'] = int(row['index'] in chosen)
        fit = video.backtest(rows, selected, bootstrap=10)
        self.assertFalse(fit['passed'])
        self.assertFalse(fit['checks']['correct'])
        self.assertTrue(fit['checks']['model_seconds'])
        self.assertEqual(selected, video.select(rows, 10)[0])

    def test_missing_score_or_partial_request_time_cannot_pass(self):
        rows = population()
        selected, _ = video.select(rows, 10)
        rows[0]['correct'] = None
        fit = video.backtest(rows, selected, bootstrap=10)
        self.assertFalse(fit['passed'])
        self.assertFalse(fit['accuracy_available'])
        rows = population()
        rows[0]['request_seconds'] = None
        self.assertFalse(video.backtest(rows, selected, bootstrap=10)['checks']['request_time_coverage'])

    def test_invalid_timing_weight_or_identity_rejected(self):
        rows = population()
        selected, _ = video.select(rows, 10)
        for bad in (dict(expansion_weight=2), dict(question_identity='wrong'), dict(inclusion_probability=0)):
            sample = copy.deepcopy(selected)
            sample[0].update(bad)
            with self.assertRaises(ValueError):
                video.backtest(rows, sample, bootstrap=10)
        rows[0]['model_seconds'] = float('nan')
        with self.assertRaises(ValueError):
            video.backtest(rows, selected, bootstrap=10)

    def test_score_probe_does_not_guess_from_answers_or_aggregates(self):
        self.assertEqual(video.sample_score('tempcompass', {'avg_accuracy': {'rating': 1}}), 1)
        self.assertEqual(video.sample_score('videomme', {'videomme_perception_score': {'score': 0}}), 0)
        self.assertEqual(video.sample_score('videommmu_perception', {'mmmu_acc': {'correct': True}}), 1)
        self.assertIsNone(video.sample_score('videommmu_perception', {'mmmu_acc': {'answer': 'A', 'parsed_pred': 'A'}}))
        self.assertIsNone(video.sample_score('videomme', {'videomme_perception_score': {'score': float('nan')}}))

    def test_saved_videommmu_candidates_use_only_explicit_pinned_helpers(self):
        scorers = dict(eval_multi_choice=lambda answer, pred: answer == pred,
                       eval_open=lambda answer, candidates: answer in candidates)
        def sample(kind, answer, prediction):
            return dict(mmmu_acc=dict(question_type=kind, answer=answer, parsed_pred=prediction))
        self.assertEqual(video.sample_score('videommmu_perception', sample('perception', 'B', 'B'), scorers), 1)
        self.assertEqual(video.sample_score('videommmu_comprehension', sample('open', 42., [41., 42.]), scorers), 1)
        self.assertIsNone(video.sample_score('videommmu_adaptation', sample('open', 'A', 'API Error'), scorers))
        self.assertIsNone(video.sample_score('videommmu_adaptation', sample('open', 'A', 'A'), scorers))

    def test_unpinned_scoring_source_is_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'utils.py'
            path.write_text('raise RuntimeError("must never execute")')
            with self.assertRaisesRegex(ValueError, 'source changed'):
                video.load_videommmu_scorers(path)

    def test_missing_raw_references_collected_for_all_suites_without_gpu(self):
        with tempfile.TemporaryDirectory() as tmp:
            repo = Path(tmp)
            path = repo / 'evaluation/protocols/result_catalog.json'
            path.parent.mkdir(parents=True)
            path.write_text(json.dumps(dict(selections={})))
            with patch('evaluation.protocols.video_protocol.load_suite', return_value=([], {'status': 'unavailable'})):
                report = video.prepare(repo)
            self.assertEqual(set(report['suites']), set(video.COUNTS))
            self.assertTrue(all(r['status'] == 'population_unavailable' for r in report['suites'].values()))
            self.assertFalse(report['video_gpu_ready'])
            self.assertTrue(report['human_review_required'])

    def test_failed_selection_still_returns_verified_numeric_population(self):
        with tempfile.TemporaryDirectory() as tmp:
            repo = Path(tmp)
            path = repo / 'evaluation/protocols/result_catalog.json'
            path.parent.mkdir(parents=True)
            path.write_text(json.dumps(dict(selections={'tempcompass/baseline_r100': {}})))
            rows = [dict(id=str(i), video_id=str(i // 3), gold='A', category='category') for i in range(9)]
            with patch.dict(video.COUNTS, {'tempcompass': 50}, clear=True), \
                 patch.dict(video.POPULATIONS, {'tempcompass': 9}, clear=True), \
                 patch('evaluation.protocols.video_protocol.load_suite', return_value=(rows, {'status': 'ready'})), \
                 patch.object(video, 'reference_population', return_value=(population(3), {'artifacts_verified': True})):
                report = video.prepare(repo)
            item = report['suites']['tempcompass']
            self.assertEqual(item['status'], 'selection_validation_failed')
            self.assertEqual(len(item['population']), 9)
            self.assertTrue(item['reference']['artifacts_verified'])
            self.assertFalse(item['accepted_for_w8'])

    def test_reference_artifact_hashes_order_and_per_question_score_binding(self):
        with tempfile.TemporaryDirectory() as tmp:
            repo = Path(tmp)
            directory = repo / 'reference'
            attempt = directory / 'attempt_fixture'
            attempt.mkdir(parents=True)
            rows = [dict(id=str(i), video_id=str(i), category='category') for i in range(3)]
            samples = [dict(doc_id=i, doc_hash='h' + str(i), target='A', avg_accuracy=dict(rating=i % 2)) for i in range(3)]
            telemetry = [dict(index=i, fused_int4_calls=20, original_input_visual_tokens=100, model_seconds=1.) for i in range(3)]
            inputs = [dict(doc_id=i, id=str(i)) for i in range(3)]
            for name, values in [('samples.jsonl', samples), ('telemetry.jsonl', telemetry), ('video_inputs.jsonl', inputs)]:
                (attempt / name).write_text(''.join(json.dumps(r) + '\n' for r in values))
            (attempt / 'exit.json').write_text(json.dumps(dict(returncode=0)))
            (attempt / 'job.json').write_text(json.dumps(dict(model='qat_w4', method='baseline', suite='tempcompass', limit=None, policy={})))
            done = dict(count=3, attempt=attempt.name, score_percent=100 / 3,
                sample_identity=video.digest([(s['doc_id'], s['doc_hash'], s['target']) for s in samples]),
                sha256={p.name: video.sha(p) for p in attempt.iterdir()})
            marker = directory / 'COMPLETE.json'
            marker.write_text(json.dumps(done))
            reference = dict(directory='reference', marker_sha256=video.sha(marker))
            with patch.dict(video.POPULATIONS, tempcompass=3):
                observed, receipt = video.reference_population(repo, 'tempcompass', rows, reference)
                self.assertEqual([r['correct'] for r in observed], [0, 1, 0])
                self.assertTrue(receipt['artifacts_verified'])
                with self.assertRaisesRegex(ValueError, 'order'):
                    video.reference_population(repo, 'tempcompass', rows[::-1], reference)
                (attempt / 'samples.jsonl').write_text('{}\n')
                with self.assertRaisesRegex(ValueError, 'hash mismatch'):
                    video.reference_population(repo, 'tempcompass', rows, reference)


if __name__ == '__main__':
    unittest.main()
