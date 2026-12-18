"""Check the screen against the local numerical evidence. No models or datasets."""
import copy
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from evaluation.audits.export_postquant_images import screened_control
from evaluation.protocols import postquant_images as p, postquant_videos as v
from evaluation.runners import run_postquant_images as runner


class ScreenTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.previous = p.read(p.STATIC/'protocol.json')
        cls.screen = v.screen(cls.previous)

    def test_exact_questions_weights_prompts_and_schedule(self):
        old = self.previous
        self.assertEqual(old, p.read(p.STATIC/'protocol.json'))
        self.assertEqual(self.screen, v.screen(old))
        expected = p.read(p.EXP/'videommmu50_indices.json')
        self.assertEqual(expected['static_004_manifest_sha256'], p.RECEIPTS[p.STATIC])
        for suite, manifest in self.screen['videos'].items():
            parent = old['videos'][suite]
            if suite.startswith('videommmu_'):
                self.assertEqual(len(manifest['selected']), 50)
                self.assertEqual(expected['suites'][suite], dict(subset_identity=manifest['subset_identity'],
                    source_indices=[r['index'] for r in manifest['selected']]))
            if suite not in v.REDRAW:
                self.assertEqual(manifest, parent)
                self.assertEqual(self.screen['video_prompt_hashes'][suite], old['video_prompt_hashes'][suite])
                continue
            self.assertNotIn('backtest', manifest)
            selected = manifest['selected']
            self.assertEqual(len({r['index'] for r in selected}), 50)
            self.assertEqual(len({r['video_identity'] for r in selected}), 50)
            prompts = {r['question_identity']:h for r,h in zip(parent['selected'],old['video_prompt_hashes'][suite])}
            self.assertEqual([prompts[r['question_identity']] for r in selected], self.screen['video_prompt_hashes'][suite])
            for group in manifest['strata']:
                rows = [r for r in selected if r['stratum_identity'] == group['stratum_identity']]
                self.assertGreater(len(rows), 0)
                self.assertEqual(len(rows), group['selected_questions'])
                self.assertAlmostEqual(sum(r['expansion_weight'] for r in rows), group['population_questions'])
                for row in rows:
                    self.assertAlmostEqual(row['expansion_weight'] * row['inclusion_probability'], 1.)
        tasks = p.cells(dict(self.screen, retention=.1, video_only=True))
        self.assertEqual(len(tasks), 30)
        self.assertEqual(sum(len(self.screen['videos'][s]['selected']) for s,m in tasks), 5100)

    def test_controls_match_source_rows_and_reject_drift(self):
        for suite in v.REDRAW:
            manifest = copy.deepcopy(self.screen['videos'][suite])
            job = dict(suite=suite, video_manifest=manifest)
            rows = list(v.job_controls(job))
            self.assertEqual([r['index'] for r in rows], list(range(50)))
            for r,item in zip(rows, manifest['selected'], strict=True):
                self.assertEqual(r['source_index'], item['index'])
                self.assertEqual(r['expansion_weight'], item['expansion_weight'])
                self.assertEqual(r['question_identity'], item['question_identity'])
            manifest['selected'][0]['expansion_weight'] += 1
            with self.assertRaisesRegex(ValueError, 'manifest drift'):
                list(v.job_controls(job))

    def test_historical_scores_use_screened_questions_only(self):
        for suite,correct in zip(v.REDRAW, [18,7]):
            manifest = copy.deepcopy(self.screen['videos'][suite])
            directory = p.STATIC/p.cell(suite,'baseline')
            other = screened_control(directory,manifest)
            self.assertEqual((other['count'],other['score_percent']), (50,2*correct))
            self.assertEqual(other['output_cutoffs'],0)
            manifest['selected'][0]['question_identity'] = 'bad'
            with self.assertRaisesRegex(ValueError, 'question mismatch'):
                screened_control(directory,manifest)

    def test_screen_rejects_old_pending_queue(self):
        with TemporaryDirectory() as tmp, patch.object(p,'EXP',Path(tmp)):
            out = Path(tmp)/'outputs/old'
            runner.pin(out/'full/protocol.json',dict(video_only=True,retention=.1,videos=self.previous['videos']))
            with patch('sys.argv',['runner','status','--video-only','--videommmu-50','--output',str(out)]):
                with self.assertRaisesRegex(ValueError, 'different retention or scope'):
                    runner.main()

    def test_completion_requires_new_harness_identity(self):
        suite = v.REDRAW[0]
        sample = self.screen['videos'][suite]
        identity = p.digest('screened documents and targets')
        frozen = dict(self.screen, retention=.1, video_only=True, policy={}, model_paths={'released_bf16':'bf16'},
                      video_preflight={suite:dict(requests=50,sample_identity=identity)})
        historical = p.read(p.STATIC/p.cell(suite,'baseline')/'completion.json')
        with TemporaryDirectory() as tmp, patch('subprocess.Popen'):
            root = Path(tmp)
            _, attempt, _ = runner.launch(root,frozen,None,(suite,'baseline'),'0',['0','uuid','A100','0','40000'],1)
            runner.pin(attempt/'runtime.json', dict(runtime='BF16',converted_modules=0,fused_calls=0))
            runner.pin(attempt/'exit.json', dict(returncode=0))
            for name in ('telemetry.jsonl','private.jsonl','samples.jsonl','scoring_numeric.jsonl','results.json','dataset.json'):
                (attempt/name).touch()
            validated = dict(metric=historical['metric'],count=50,score_percent=40,sample_identity=identity,
                             population_estimates=dict(subset_identity=sample['subset_identity']))
            runner.pin(attempt/'validated.json', validated)
            runner.pin(attempt.parent/'COMPLETE.json', dict(validated,attempt=attempt.name,
                       sha256={path.name:runner.sha(path) for path in attempt.iterdir()}))
            self.assertEqual(p.completion(root,frozen,suite,'baseline')['count'], 50)
            frozen['video_preflight'][suite]['sample_identity'] = historical['sample_identity']
            with self.assertRaisesRegex(ValueError,'Invalid completion'):
                p.completion(root,frozen,suite,'baseline')
