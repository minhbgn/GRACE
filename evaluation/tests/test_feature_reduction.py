"""Synthetic CPU contracts; no pretrained weights, data or GPU execution."""
from dataclasses import replace
import json
from pathlib import Path
import tempfile
import subprocess
import sys
import unittest
from unittest.mock import patch

import torch

from evaluation.protocols.feature_selectors import (
    ReductionConfig, dart_select, select_raters, sparse_plan, density_clusters,
)
from evaluation.protocols.feature_reduction_runtime import (
    FeatureReduction, FeatureMeasuredGenerator, feature_greedy, apply_groups, rater_attention,
)
from evaluation.protocols.feature_reduction_contract import (
    CONTRACT, configurations, source_identity, validate_gate,
)
from evaluation.protocols.token_reduction_runtime import prepare_features, decoder_greedy
from evaluation.tests.test_fastv import tiny_model, image_inputs
from evaluation.tests.dynamic_fastv_checks import append_token, native_uncached_logits
from evaluation.tests.feature_reduction_checks import adapter_checks

ROOT = Path(__file__).resolve().parents[2]


def large_inputs():
    inputs = image_inputs()
    ids = torch.tensor([[1, 122] + [120] * 16 + [123, 3, 4, 5, 6, 7, 8]])
    inputs.update(input_ids=ids, attention_mask=torch.ones_like(ids),
        mm_token_type_ids=(ids == 120).long(), image_grid_thw=torch.tensor([[1, 8, 8]]),
        pixel_values=torch.randn(64, 3 * 2 * 16 * 16))
    return inputs


class SelectorTests(unittest.TestCase):
    def test_fixed_budget_ranking_matches_pinned_sparsevlm_scores(self):
        fixture = json.loads((ROOT / 'evaluation/provenance/feature_reduction/selector_fixtures.json').read_text())['sparsevlm_fixed_fixture']
        priority = torch.tensor(fixture['priority'])
        kept, groups, _, _ = sparse_plan(priority, torch.ones(priority.shape[1], 4),
            ReductionConfig('sparsevlm_fixed', fixture['retention']))
        self.assertEqual(kept.tolist(), fixture['expected_visual_ranks'])
        self.assertEqual(groups, [])

    def test_dart_exact_pinned_author_outputs(self):
        fixtures = json.loads((ROOT / 'evaluation/provenance/feature_reduction/selector_fixtures.json').read_text())
        for fixture in fixtures['fixtures']:
            hidden, keys = torch.tensor(fixture['hidden']), torch.tensor(fixture['keys'])
            mask = torch.zeros(len(hidden), dtype=torch.bool)
            mask[fixture['visual_positions']] = True
            config = ReductionConfig('dart', fixture['retention'], image_pivots=2, text_pivots=2)
            kept, trace = dart_select(hidden, keys, mask, config)
            self.assertEqual(kept[mask[kept]].tolist(), fixture['expected_visual_positions'])
            self.assertEqual(trace['actual_visual_tokens'], 6)
            self.assertEqual(kept[~mask[kept]].tolist(), (~mask).nonzero().flatten().tolist())

    def test_dart_quota_adds_pivots_ties_small_pool_and_nonfinite(self):
        hidden, keys = torch.ones(10, 4), torch.ones(10, 2)
        mask = torch.tensor([False] + [True] * 8 + [False])
        config = ReductionConfig('dart', .5, image_pivots=2, text_pivots=1)
        kept, trace = dart_select(hidden, keys, mask, config)
        self.assertEqual(trace['image_pivot_positions'], [1, 2])
        self.assertEqual(trace['actual_visual_tokens'], 5)  # 2 + floor(4/3)*3
        self.assertEqual(kept.tolist(), [0, 1, 2, 3, 4, 5, 9])
        kept, trace = dart_select(hidden, keys, mask, replace(config, retention=.001, image_pivots=0))
        self.assertEqual(trace['actual_visual_tokens'], 1)
        with self.assertRaisesRegex(ValueError, 'Nonfinite'):
            dart_select(hidden * float('nan'), keys, mask, config)

    def test_raters_independent_equation_and_flat_fallback(self):
        torch.manual_seed(17)
        hidden = torch.randn(10, 8)
        mask = torch.tensor([False] + [True] * 5 + [False] * 4)
        expected_relation = torch.stack([
            torch.softmax(torch.tensor([float(hidden[v] @ hidden[t]) for t in range(6, 10)]), 0)
            for v in range(1, 6)]).mean(0)
        expected = [i + 6 for i, value in enumerate(expected_relation) if value > expected_relation.mean()]
        self.assertEqual(select_raters(hidden, mask).tolist(), expected)
        self.assertEqual(select_raters(torch.zeros_like(hidden), mask).tolist(), [6])

    def test_rank_adaptation_distinct_from_fixed_r_and_rounding(self):
        visual = torch.arange(32.).reshape(8, 4)
        rank_one = torch.tensor([[1., 2., 3., 4., 5., 6., 7., 8.]]).repeat(3, 1)
        rank_three = torch.zeros(3, 8)
        rank_three[:, :3] = torch.eye(3)
        config = ReductionConfig('sparsevlm', .5, recycle_fraction=0.)
        kept, groups, _, evidence = sparse_plan(rank_one, visual, config)
        self.assertEqual(evidence['priority_rank'], 1)
        self.assertEqual(len(kept), 5)  # 8-floor(.5*(8-1))
        self.assertEqual(groups, [])
        self.assertEqual(len(sparse_plan(rank_three, visual, config)[0]), 6)
        self.assertEqual(len(sparse_plan(rank_one, visual, replace(config, method='sparsevlm_fixed'))[0]), 4)
        self.assertEqual(len(sparse_plan(rank_one * 0, visual, config)[0]), 4)

    def test_recycle_disjoint_groups_highest_dropped_and_sum(self):
        priority = torch.arange(1., 13)[None]
        features = torch.arange(48.).reshape(12, 4)
        config = ReductionConfig('sparsevlm', .1, recycle_fraction=.6, cluster_fraction=.3)
        kept, groups, centers, evidence = sparse_plan(priority, features, config)
        all_members = kept.tolist() + [int(i) for g in groups for i in g]
        self.assertEqual(len(all_members), len(set(all_members)))
        for group, center in zip(groups, centers):
            self.assertIn(center, group.tolist())
        self.assertEqual(evidence['recycled_source_tokens'], int(9 * .6) + 1)
        chosen = sorted(int(i) for g in groups for i in g)
        self.assertEqual(chosen, list(range(3, 9)))
        merged, _, assignment = density_clusters(features, 3)
        for i in range(3):
            torch.testing.assert_close(merged[i], features[assignment == i].sum(0))
        repeated = density_clusters(torch.ones(8, 4), 3)
        for a, b in zip(repeated, density_clusters(torch.ones(8, 4), 3)):
            torch.testing.assert_close(a, b, rtol=0, atol=0)

    def test_grouping_preserves_text_original_rope_and_sums_pending_deepstack(self):
        hidden = torch.arange(40.).reshape(1, 10, 4)
        mask = torch.tensor([[False] + [True] * 7 + [False] * 2])
        positions = torch.arange(10).expand(3, 1, 10).clone()
        positions[1] *= 4
        deep = [hidden[mask] * 2, hidden[mask] * 3]
        snapshots = [t.clone() for t in [hidden, positions, mask, *deep]]
        (h, p, m, d), indices, _ = apply_groups(hidden, positions, mask, deep,
            [torch.tensor([0]), torch.tensor([2, 3]), torch.tensor([5, 6])], [0, 3, 6])
        torch.testing.assert_close(h[~m], hidden[~mask], rtol=0, atol=0)
        torch.testing.assert_close(p, positions[..., indices], rtol=0, atol=0)
        for level, multiplier in zip(d, [2, 3]):
            torch.testing.assert_close(level, h[m] * multiplier)
        for actual, expected in zip([hidden, positions, mask, *deep], snapshots):
            torch.testing.assert_close(actual, expected, rtol=0, atol=0)

    def test_config_rejects_invalid_scopes(self):
        base = ReductionConfig('dart', .5)
        for config in (replace(base, retention=0), replace(base, retention=float('nan')),
                       replace(base, method='other'), replace(base, score_layers=()),
                       replace(base, score_layers=(2, 1)), replace(base, score_layers=(3,)),
                       replace(base, score_layers=(0, 1)), replace(base, image_pivots=-1),
                       replace(base, recycle_fraction=2), replace(base, rank_atol=-1)):
            with self.assertRaises(ValueError):
                config.validate(4)


class RuntimeTests(unittest.TestCase):
    @torch.inference_mode()
    def test_bf16_noop_and_multistage_checks_and_explicit_fp16_opt_in(self):
        for backend in ('eager', 'sdpa'):
            model = tiny_model(backend).bfloat16()
            features = prepare_features(model, {k:v.bfloat16() if v.is_floating_point() else v
                for k,v in large_inputs().items()})
            for method in ('dart', 'sparsevlm_fixed', 'sparsevlm'):
                config = ReductionConfig(method, .5, score_layers=(0, 1, 2) if method == 'sparsevlm' else (1,),
                                         image_pivots=1, text_pivots=1)
                check = adapter_checks(model, features, config)
                self.assertEqual(check['status'], 'passed', check['failures'])
        model = tiny_model().half()
        features = prepare_features(model, {k:v.half() if v.is_floating_point() else v for k,v in image_inputs().items()})
        state = FeatureReduction(model, features, ReductionConfig('dart', .5, allow_fp16=True))
        self.assertTrue(bool(torch.isfinite(state.forward()).all()))

    @torch.inference_mode()
    def test_multiple_rater_rows_match_native_eager_attention(self):
        model = tiny_model('eager')
        layer = model.model.language_model.layers[1]
        hidden = layer.input_layernorm(torch.randn(1, 13, 32))
        positions = torch.arange(13).expand(3, 1, 13).clone()
        positions[1, :, 2:6] = torch.tensor([2, 2, 3, 3])
        rope = model.model.language_model.rotary_emb(hidden, positions)
        mask = torch.full((1, 1, 13, 13), torch.finfo(hidden.dtype).min).triu(1)
        _, reference = layer.self_attn(hidden, position_embeddings=rope, attention_mask=mask)
        raters = torch.tensor([6, 9, 12])
        actual = rater_attention(layer.self_attn, hidden, rope, raters)
        torch.testing.assert_close(actual, reference.mean(1)[0, raters], rtol=1e-6, atol=1e-7)
        self.assertEqual(float(actual[0, 7:].sum()), 0.)

    @torch.inference_mode()
    def test_noop_native_logits_cached_decode_greedy_every_method(self):
        for backend in ('eager', 'sdpa'):
            model = tiny_model(backend)
            features = prepare_features(model, image_inputs())
            for method in ('dart', 'sparsevlm_fixed', 'sparsevlm'):
                config = ReductionConfig(method, 1., score_layers=(0, 1, 2) if method == 'sparsevlm' else (1,))
                state = FeatureReduction(model, features, config)
                torch.testing.assert_close(state.forward(), native_uncached_logits(model, features), rtol=1e-5, atol=1e-6)
                native, _ = decoder_greedy(model, features, 4, set(), fixed=True)
                actual, stats = feature_greedy(model, features, 4, set(), config, fixed=True)
                self.assertTrue(torch.equal(native, actual))
                self.assertEqual(stats['selection_calls'], 0)
                self.assertEqual(stats['final_kv_tokens_by_layer'], [12] * 4)

    @torch.inference_mode()
    def test_pruned_cached_decode_fixed_plan_replay_and_lineage_each_method(self):
        for method in ('dart', 'sparsevlm_fixed', 'sparsevlm'):
            for backend in ('eager', 'sdpa'):
                model = tiny_model(backend)
                features = prepare_features(model, large_inputs())
                config = ReductionConfig(method, .25, score_layers=(0, 1, 2) if method == 'sparsevlm' else (1,),
                                         image_pivots=1, text_pivots=1, recycle_fraction=.5, cluster_fraction=.1)
                snapshots = [t.clone() for t in [*features[:3], *features[3]]]
                state = FeatureReduction(model, features, config)
                prefix, embedding = features, None
                for step in range(5):
                    actual = state.forward(embedding)
                    replay = FeatureReduction(model, prefix, config)
                    expected = replay.forward(use_cache=False, replay_events=state.replay_events)
                    torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-6)
                    token = torch.tensor([[10 + step]])
                    embedding = model.model.get_input_embeddings()(token)
                    prefix = append_token(model, prefix, token, int(features[1].max()) + 1 + step)
                self.assertLess(min(state.layer_visual), 16)
                self.assertEqual(len(state.events), len(config.score_layers))
                self.assertEqual(state.cache_history[-1], [n + 4 for n in state.layer_tokens])
                visual_positions = set(features[2][0].nonzero().flatten().tolist())
                for event in state.events:
                    members = [i for g in event['visual_lineage'] for i in g]
                    self.assertEqual(len(members), len(set(members)))
                    self.assertTrue(set(members) <= visual_positions)
                    self.assertEqual(event['pruning_boundary'], event['score_layer'] + 1)
                for actual, expected in zip([*features[:3], *features[3]], snapshots):
                    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
                json.dumps(state.telemetry(), allow_nan=False)

    @torch.inference_mode()
    def test_eos_fixed_cap_repeated_requests_text_only_and_guards(self):
        model = tiny_model()
        features = prepare_features(model, image_inputs())
        for method in ('dart', 'sparsevlm_fixed', 'sparsevlm'):
            config = ReductionConfig(method, .5, image_pivots=1, text_pivots=1)
            first = int(FeatureReduction(model, features, config).forward().argmax(-1))
            stopped, _ = feature_greedy(model, features, 5, {first}, config)
            self.assertEqual(stopped.numel(), 1)
            a, sa = feature_greedy(model, features, 5, {first}, config, fixed=True)
            b, sb = feature_greedy(model, features, 5, {first}, config, fixed=True)
            self.assertEqual(a.numel(), 5)
            self.assertTrue(torch.equal(a, b))
            self.assertEqual(sa['selection_events'], sb['selection_events'])
            text = prepare_features(model, dict(input_ids=torch.tensor([[1, 2, 3]])))
            a, stats = feature_greedy(model, text, 3, set(), config)
            b, _ = decoder_greedy(model, text, 3, set())
            self.assertTrue(torch.equal(a, b))
            self.assertEqual(stats['selection_calls'], 0)
        for cap in (0, -1, True, 1024):
            with self.assertRaises(ValueError):
                feature_greedy(model, features, cap, set(), config)
        state = FeatureReduction(model, features, config)
        with self.assertRaises(ValueError):
            state.forward(features[0][:, :1])
        state.forward()
        with self.assertRaises(ValueError):
            state.forward()
        with self.assertRaises(ValueError):
            state.forward(features[0][:, :2])
        with self.assertRaisesRegex(ValueError, 'FP16'):
            FeatureReduction(model, (features[0].half(), *features[1:]), config)
        with self.assertRaisesRegex(ValueError, 'Nonfinite'):
            FeatureReduction(model, (features[0] * float('nan'), *features[1:]), config)
        with torch.autocast('cpu', dtype=torch.float16):
            with self.assertRaisesRegex(RuntimeError, '--allow-fp16'):
                FeatureReduction(model, features, config)
        with self.assertRaises(ValueError):
            FeatureReduction(model.train(), features, config)
        with self.assertRaisesRegex(ValueError, 'FP16'):
            FeatureReduction(model.eval().half(), features, config)

    @torch.inference_mode()
    def test_bounded_checks_and_fault_injection(self):
        model = tiny_model()
        features = prepare_features(model, large_inputs())
        for method in ('dart', 'sparsevlm_fixed', 'sparsevlm'):
            config = ReductionConfig(method, .5, image_pivots=1, text_pivots=1)
            self.assertEqual(adapter_checks(model, features, config)['status'], 'passed')
            with patch('evaluation.tests.feature_reduction_checks.native_uncached_logits', return_value=torch.zeros(1, 1, 128)):
                self.assertEqual(adapter_checks(model, features, config)['status'], 'failed')

    @torch.inference_mode()
    def test_measured_matrix_dispatch_telemetry_and_input_rejections(self):
        model = tiny_model()
        for method in ('dart', 'sparsevlm_fixed', 'sparsevlm'):
            job = dict(model='qat_w8', method=method, retention=.5, w8_runtime='reference', policy=dict(
                max_new_tokens=3, profile_samples=0, profile_tokens=3,
                w8_precision_policy=dict(allow_fp16=False),
                feature_reduction={method:dict(score_layers=[1], image_pivots=1, text_pivots=1)}))
            with tempfile.TemporaryDirectory() as tmp, patch('torch.cuda.synchronize'), \
                    patch('torch.cuda.reset_peak_memory_stats'), patch('torch.cuda.max_memory_allocated', return_value=0):
                generator = FeatureMeasuredGenerator(model, job, tmp, dict(fused_calls=0))
                inputs = image_inputs()
                output = generator(**inputs)
                record = json.loads((Path(tmp) / 'telemetry.jsonl').read_text())
                self.assertEqual(record['method_variant'], method)
                self.assertEqual(record['selection_calls'], 1)
                self.assertEqual(output.shape[1], 9 + record['output_text_tokens'])
                self.assertEqual(record['prefill_token_layer_workload'], sum(record['decoder_layer_tokens']))
                for bad in (dict(inputs, pixel_values_videos=torch.zeros(1)),
                            dict(inputs, image_grid_thw=torch.ones(2, 3, dtype=torch.long)),
                            dict(inputs, attention_mask=inputs['attention_mask'] * 0)):
                    with self.assertRaises(ValueError):
                        generator(**bad)


class GateAndAuditTests(unittest.TestCase):
    def test_matrix_plan_records_separate_variants_budget_semantics_and_precision(self):
        config = ROOT / 'experiments/qat_w8a16_fastv_576_seed42/feature_reduction.json'
        command = [sys.executable, str(ROOT / 'evaluation/runners/run_token_reduction_matrix.py'),
            'plan', '--experiment', str(ROOT / 'experiments/qat_w8a16_fastv_576_seed42/experiment.json'),
            '--models', 'qat_w8', '--suites', 'mmstar', '--methods', 'dart,sparsevlm_fixed,sparsevlm',
            '--retentions', '1,.5', '--w8-runtime', 'packed', '--attn', 'sdpa',
            '--reduction-config', str(config)]
        result = subprocess.run(command, capture_output=True, text=True)
        self.assertEqual(result.returncode, 0, result.stderr)
        plan = json.loads(result.stdout)
        self.assertEqual(plan['configurations'], [['baseline', 1.], ['dart', .5], ['sparsevlm_fixed', .5], ['sparsevlm', .5]])
        self.assertFalse(plan['policy']['w8_precision_policy']['allow_fp16'])
        self.assertEqual(plan['policy']['feature_reduction']['sparsevlm']['score_layers'], [1, 5, 14])
        for args in (command[:-2], command + ['--suites', 'videomme'], command + ['--models', 'qat_w4']):
            self.assertNotEqual(subprocess.run(args, capture_output=True).returncode, 0)

    def test_supplemental_gate_export_exact_hash_trace_curation_and_tamper_failure(self):
        from evaluation.tests.test_export_run_audit import ExportTests
        from evaluation.audits import export_run_audit as audit
        fixture = ExportTests('runTest')
        fixture.setUp()
        self.addCleanup(fixture.doCleanups)
        destination = fixture.config.with_name('sparsevlm_r050')
        fixture.config.rename(destination)
        fixture.config, fixture.attempt = destination, destination / 'attempt_fixture'
        fixture.rows[1]['method'] = 'sparsevlm'
        gate = fixture.repo / 'outputs/feature_gate/report.json'
        fixture.write(gate, dict(status='passed', contract=CONTRACT,
            w8_gate_sha256=audit.sha(fixture.gate), checks=[dict(status='passed',
            prompt='PRIVATE', config=dict(method='sparsevlm', retention=.5),
            telemetry=dict(selection_events=[dict(priority_rank=2)]))]))
        fixture.protocol['policy']['feature_reduction_gate_sha256'] = audit.sha(gate)
        fixture.write(fixture.run / 'protocol.json', fixture.protocol)
        for row in fixture.rows:
            attempt = fixture.run / 'qat_w8/mmstar' / f'{row["method"]}_r{round(row["retention"] * 100):03d}' / 'attempt_fixture'
            job = json.loads((attempt / 'job.json').read_text())
            job.update(method=row['method'], policy=fixture.protocol['policy'])
            fixture.write(attempt / 'job.json', job)
            row['result']['sha256']['job.json'] = audit.sha(attempt / 'job.json')
            fixture.write(attempt.parent / 'COMPLETE.json', row['result'])
        fixture.telemetry(fixture.attempt / 'telemetry.jsonl', method_variant='sparsevlm',
            method_config=dict(method='sparsevlm', retention=.5), decoder_layer_tokens=[8, 6],
            decoder_token_layer_workload=16,
            selection_events=[dict(priority_rank=2, visual_lineage=[[2, 4], [3]], reconstruction='sum')])
        fixture.refresh()
        fixture.export()
        audit.verify(fixture.output)
        self.assertTrue((fixture.output / 'feature_reduction_gate.json').is_file())
        record = json.loads((fixture.output / 'qat_w8/mmstar/sparsevlm_r050/telemetry-000.jsonl').read_text())
        self.assertEqual(record['selection_events'][0]['visual_lineage'], [[2, 4], [3]])
        self.assertNotIn('PRIVATE', (fixture.output / 'feature_reduction_gate.json').read_text())
        gate.write_text('{}')
        with self.assertRaises(ValueError):
            audit.export(fixture.run, fixture.output.with_name('tamper'), fixture.gate, fixture.repo, reduction_gate=gate)

    def test_gate_rejects_stale_sources_uncovered_config_failed_checks_and_precision(self):
        options = dict(dart=dict(score_layers=[1], image_pivots=2, text_pivots=2))
        settings = dict(methods=['dart'], ratios=[1., .5], options=options, w8_gate_hash='a' * 64,
                        attention='sdpa', runtime='packed', allow_fp16=False)
        config = configurations(['dart'], [.5], options)[0]
        report = dict(status='passed', contract=CONTRACT, source_identity=source_identity(),
            w8_gate_sha256='a' * 64, attention='sdpa', runtime='packed', allow_fp16=False,
            quality_status='not_evaluated', deployment_validated=False,
            checks=[dict(status='passed', config=config, failures=[], repeat_exact=True,
                fused_w8_calls=12, native_checks=[dict(passed=True, greedy_exact=True)] * 4,
                pruned_replay_checks=[dict(passed=True, greedy_exact=True)] * 4,
                telemetry=dict(method_config=config, selection_calls=1, selection_events=[{}],
                    decoder_layer_visual_tokens=[4, 4, 2, 2]))])
        validate_gate(report, **settings)
        for updates in (dict(status='failed'), dict(source_identity={}), dict(allow_fp16=True),
                        dict(checks=[]), dict(w8_gate_sha256='b' * 64), dict(deployment_validated=True)):
            with self.assertRaises(ValueError):
                validate_gate(dict(report, **updates), **settings)
        with self.assertRaises(ValueError):
            validate_gate(report, **dict(settings, ratios=[.25]))
        for changes in (dict(native_checks=[]), dict(pruned_replay_checks=[]),
                        dict(repeat_exact=False), dict(fused_w8_calls=0), dict(telemetry={})):
            broken = dict(report, checks=[dict(report['checks'][0], **changes)])
            with self.assertRaises(ValueError):
                validate_gate(broken, **settings)

    def test_curated_audit_keeps_numeric_events_without_prompt_or_tokens(self):
        from evaluation.audits.export_run_audit import curate, TELEMETRY_FIELDS
        record = dict(method_variant='sparsevlm', method_config=dict(method='sparsevlm', retention=.5),
            selection_events=[dict(score_layer=1, visual_lineage=[[2, 4], [3]], priority_rank=2,
                reconstruction='sum', prompt='private')], generated_token_ids=[1, 2], prompt='private')
        curated = curate({k:v for k,v in record.items() if k in TELEMETRY_FIELDS})
        self.assertEqual(curated['selection_events'][0]['visual_lineage'], [[2, 4], [3]])
        self.assertEqual(curated['selection_events'][0]['reconstruction'], 'sum')
        self.assertNotIn('private', json.dumps(curated))
        self.assertNotIn('generated_token_ids', curated)


if __name__ == '__main__':
    torch.set_num_threads(1)
    unittest.main()
