"""Stdlib-only frozen populations, readiness and per-cell evidence contracts."""
from __future__ import annotations

from collections import defaultdict
import hashlib
import json
import math
from pathlib import Path
import random

from evaluation.audits.export_run_audit import Evidence, component, sha, verify
from evaluation.protocols.video_representative import allocation, backtest, digest

RUN_CONTRACT = 'postquant_static_w8_v1'
IMAGE_SUITES = ['hallusionbench', 'mmbench', 'scienceqa', 'ai2d', 'mmmu', 'seedbench_img', 'mmstar']
VIDEO_SUITES = ['tempcompass', 'videomme', 'videommmu_perception', 'videommmu_comprehension', 'videommmu_adaptation']
SOURCE_FILES = (
    'evaluation/protocols/postquant_static.py', 'evaluation/protocols/video_fastv_runtime.py',
    'evaluation/protocols/video_fastv_contract.py',
    'evaluation/protocols/postquant_video_worker.py', 'evaluation/protocols/video_memory_runtime.py',
    'evaluation/protocols/video_protocol.py', 'evaluation/protocols/video_population.py',
    'evaluation/protocols/video_representative.py', 'evaluation/protocols/image_pilot.py',
    'evaluation/runners/run_postquant_static.py', 'evaluation/tests/check_video_fastv_w8.py',
    'evaluation/tests/video_fastv_checks.py', 'evaluation/audits/export_postquant_static.py',
)


def code_identity(repo):
    repo = Path(repo)
    reviewed = read(repo / 'reports/run_audits/static_pilot_continued_001_pilot_32_20261210T061732_997149Z/audit.json')
    names = set(SOURCE_FILES) | set(reviewed['source_files_at_export'])
    return {name: sha(repo / name) for name in sorted(names)}


def read(path):
    return json.loads(Path(path).read_text())


def build_policy(reviewed, images, gate_sha256, spec):
    """Compose the image/video policy explicitly, before harness or asset probes.

    The reviewed image pilot has no video_fps. Do not rely on optional fields
    from that historical protocol to define a new video execution contract.
    """
    from evaluation.protocols.w8_gate_contract import precision_policy
    expected = dict(kind=RUN_CONTRACT, model='qat_w8', methods=['baseline', 'fastv'], retentions=[1., .5],
        seed=42, attention='sdpa', score_layer=1,
        max_new_tokens=256, video_fps=2, allow_fp16=False,
        profile_samples=3, profile_warmup=1, profile_repeats=3, profile_tokens=32,
        cutoff_policy='record_and_continue')
    invalid = [k for k, value in expected.items() if k not in spec or spec[k] != value]
    inherited = dict(seed=42, image_max_pixels=589824, image_min_pixels=4096)
    invalid += ['reviewed.' + k for k, value in inherited.items() if reviewed.get(k) != value]
    if 'video_fps' in reviewed and reviewed['video_fps'] != expected['video_fps']:
        invalid.append('reviewed.video_fps')
    if invalid:
        raise ValueError('Missing/unsupported static execution policy: ' + ', '.join(invalid))
    policy = dict(reviewed, image_pilot=images, video_fps=spec['video_fps'],
        methods=list(spec['methods']), retentions=list(spec['retentions']), w8_runtime='packed',
        w8_gate_sha256=gate_sha256, w8_precision_policy=precision_policy(False),
        max_new_tokens=spec['max_new_tokens'], fastv_score_layer=spec['score_layer'], attention=spec['attention'],
        profile_samples=spec['profile_samples'], profile_warmup=spec['profile_warmup'],
        profile_repeats=spec['profile_repeats'], profile_tokens=spec['profile_tokens'],
        cutoff_policy=spec['cutoff_policy'])
    policy.pop('pilot_cutoff_policy', None)
    return policy


def pin(path, value):
    path = Path(path)
    if path.exists():
        if read(path) != value:
            raise ValueError('Frozen protocol/receipt differs: ' + str(path))
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    # Exclusive creation, never overwrite an existing protocol or completion.
    with path.open('x') as stream:
        json.dump(value, stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write('\n')


def question_subset(population, count, seed=42, bins=5):
    """One prespecified SRSWOR question sample within metadata/workload strata.

    Unlike the original one-question/video design, multiple questions per video
    are allowed and pi=n_h/N_h. Selection reads no correctness or measured time.
    """
    if (type(count) is not int or not 1 <= count <= len(population) or bins != 5 or seed != 42 or
            len({r['index'] for r in population}) != len(population)):
        raise ValueError('Invalid prespecified question sampling request')
    categories = defaultdict(list)
    for row in population:
        if not math.isfinite(row['original_visual_tokens']) or row['original_visual_tokens'] <= 0:
            raise ValueError('Nonpositive visual workload')
        categories[row['category_identity']].append(row)
    strata = defaultdict(list)
    for category, rows in sorted(categories.items()):
        ordered = sorted(rows, key=lambda r: (r['original_visual_tokens'], r['question_identity']))
        for rank, row in enumerate(ordered):
            name = digest([category, min(bins - 1, rank * bins // len(ordered))])
            strata[name].append(row)
    quotas = allocation({name: len(rows) for name, rows in strata.items()}, count)
    rng, chosen, descriptions = random.Random(seed), [], []
    for name, rows in sorted(strata.items()):
        n, total = quotas[name], len(rows)
        descriptions.append(dict(stratum_identity=name, population_questions=total, selected_questions=n))
        for row in rng.sample(sorted(rows, key=lambda r: r['index']), n):
            chosen.append(dict(index=row['index'], question_identity=row['question_identity'],
                video_identity=row['video_identity'], stratum_identity=name,
                inclusion_probability=n / total, expansion_weight=total / n))
    return sorted(chosen, key=lambda r: r['index']), descriptions


def design_intervals(population, selected):
    """Finite-population stratified-SRS variance for the revised question design.

    Conditional on fixed saved W4 outcomes, not a model-generalization interval.
    Uses sample stratum variances and reports missing variance for singleton
    noncensus strata. Original cluster-design bootstrap is not reused here.
    """
    by_index = {r['index']: r for r in population}
    strata = defaultdict(list)
    for item in selected:
        strata[item['stratum_identity']].append(item)
    result = dict(method='stratified_question_SRSWOR_normal_v1', conditional_on_saved_w4=True)
    for metric in ('correct', 'model_seconds'):
        variance = 0.
        unavailable = False
        estimate = sum(item['expansion_weight'] * by_index[item['index']][metric] for item in selected)
        for rows in strata.values():
            n = len(rows)
            total = rows[0]['expansion_weight'] * n
            if not all(math.isclose(r['expansion_weight'], total / n) for r in rows):
                raise ValueError('Unequal weights inside a question SRS stratum')
            if math.isclose(n, total):
                continue
            if n < 2:
                unavailable = True
                continue
            values = [by_index[r['index']][metric] for r in rows]
            mean = sum(values) / n
            sample_variance = sum((v - mean)**2 for v in values) / (n - 1)
            variance += total**2 * (1 - n / total) * sample_variance / n
        result[metric] = dict(projected_total=estimate, variance=None if unavailable else variance,
            projected_total_ci95=None if unavailable else [estimate - 1.96 * math.sqrt(variance),
                                                           estimate + 1.96 * math.sqrt(variance)])
    return result


def prepare_videos(repo, spec, *, original_only=False):
    bundle = Path(repo) / spec['review_bundle']
    verify(bundle)
    if sha(bundle / 'manifest.json') != spec['review_manifest_sha256']:
        raise ValueError('Review bundle differs from reviewed cohort')
    source = read(bundle / 'video_cpu_preparation.json')
    revision = spec['video_revision']
    result = {}
    for suite in VIDEO_SUITES:
        old = source['suites'][suite]
        if not old.get('reference', {}).get('artifacts_verified') or len(old['population']) != old['expected_population']:
            raise ValueError('Full verified historical reference missing: ' + suite)
        population = old['population']
        use_original = original_only or suite in revision['preserve_passed_manifests']
        if use_original:
            selected, strata = old['selected'], old['strata']
            check = backtest(population, selected)
            interval = dict(method='original_conditional_video_bootstrap',
                correct=check.get('correct'), model_seconds=check['model_seconds'])
        else:
            selected, strata = question_subset(population,
                revision['failed_suite_question_counts'][suite], revision['seed'], revision['bins'])
            # Point checks are unchanged. Suppress the old-design bootstrap;
            # the new design has its own finite-population variance estimate.
            check = backtest(population, selected, bootstrap=1)
            for metric in ('correct', 'model_seconds', 'request_seconds'):
                if metric in check:
                    check[metric].pop('projected_total_ci95', None)
            interval = design_intervals(population, selected)
        indexed = {r['index']: r for r in population}
        result[suite] = dict(population_count=len(population), population_identity=old['population_identity'],
            annotation_sha256=old['annotation_sha256'], source_reference=old['reference'],
            design='original_video_clusters' if use_original else revision['kind'], seed=42,
            selected=selected, strata=strata, backtest=check, uncertainty=interval,
            subset_identity=digest(selected), ready_for_adapter_gated_measurement=check['passed'],
            quality_equivalence_validated=False, fresh_w8_timing_validated=False,
            historical_w4_sample_model_seconds=sum(indexed[r['index']]['model_seconds'] for r in selected),
            selected_video_count=len({r['video_identity'] for r in selected}))
    return result


def full_image_manifests(suites=IMAGE_SUITES):
    from evaluation.runners.run_local_development import source_samples, suite_args
    from evaluation.audits.summarize_constrained_evals import EXPECTED
    from evaluation.protocols.image_pilot import identity, present, single_image_mmmu
    import pyarrow.parquet as pq
    result = {}
    for suite in suites:
        source, args = source_samples(suite), suite_args(suite)
        if len(source) != EXPECTED[suite]:
            raise ValueError('Image source changed: ' + suite)
        if suite == 'scienceqa':
            problems = read(args.problems)
            eligible = [i for i, (key, _) in enumerate(source) if problems[key[0]].get('image')]
        elif suite in ('hallusionbench', 'mmmu'):
            flags = []
            for path in sorted(Path(args.data_dir).glob('*/validation-*.parquet' if suite == 'mmmu' else '*.parquet')):
                parquet = pq.ParquetFile(path)
                columns = ([k for k in parquet.schema_arrow.names if k == 'question' or k.startswith('image_')]
                           if suite == 'mmmu' else ['image'])
                for batch in parquet.iter_batches(batch_size=32, columns=columns):
                    flags.extend(single_image_mmmu(row) if suite == 'mmmu' else present(row['image'])
                                 for row in batch.to_pylist())
            if len(flags) != len(source):
                raise ValueError('Eligibility alignment mismatch: ' + suite)
            eligible = [i for i, yes in enumerate(flags) if yes]
        else:
            eligible = list(range(len(source)))
        if not eligible:
            raise ValueError('No eligible single-image questions: ' + suite)
        units = len({int(source[i][0][0]) % 1_000_000 for i in eligible}) if suite == 'mmbench' else len(eligible)
        result[suite] = dict(source_count=len(source), source_identity=identity(source),
            eligible_rows=len(eligible), eligible_units=units, units=units,
            indices=eligible, count=len(eligible), sample_identity=identity(sorted([source[i] for i in eligible], key=str)),
            scope='full_supported_single_image_population', excluded_rows=len(source) - len(eligible))
    return dict(version=1, seed=42, scope='full_supported_single_image_population', suites=result,
                max_scored_requests=2 * sum(r['count'] for r in result.values()))


def cell_id(suite, method):
    if suite not in IMAGE_SUITES + VIDEO_SUITES or method not in ('baseline', 'fastv'):
        raise ValueError('Unsupported static cell')
    return Path('qat_w8') / suite / ('baseline_r100' if method == 'baseline' else 'fastv_r050')


def check_cell(root, suite, method, protocol):
    folder = Path(root) / cell_id(suite, method)
    if not (folder / 'COMPLETE.json').exists():
        if list(folder.glob('attempt_*')):
            raise ValueError('Unfinished/failed attempt requires review; refusing automatic retry: ' + str(folder))
        return None
    tracker = Evidence(folder)
    done = tracker.read('COMPLETE.json')
    attempt = Path(component(done['attempt']))
    for name, checksum in done['sha256'].items():
        tracker.check(attempt / component(name), checksum)
    required = {'job.json', 'validated.json', 'runtime.json', 'exit.json', 'telemetry.jsonl'}
    if not required <= done['sha256'].keys():
        raise ValueError('Completion lacks required evidence')
    job, validated = tracker.read(attempt / 'job.json'), tracker.read(attempt / 'validated.json')
    if (job.get('run_contract') != RUN_CONTRACT or job['policy'] != protocol['policy'] or
            job['suite'] != suite or job['method'] != method or job['w8_runtime'] != 'packed' or
            job['model'] != 'qat_w8' or job['protocol_identity'] != digest(protocol) or
            job['model_identity'] != protocol['model_identity'] or
            job['parent_gate_sha256'] != protocol['parent_gate_sha256'] or
            job['source_identity'] != protocol['source_identity'] or
            tracker.read(attempt / 'exit.json')['returncode'] != 0 or
            {k: v for k, v in done.items() if k not in ('attempt', 'sha256')} != validated):
        raise ValueError('Completion binding mismatch')
    count = (protocol['policy']['image_pilot']['suites'][suite]['count'] if suite in IMAGE_SUITES
             else len(protocol['videos'][suite]['selected']))
    if done['count'] != count:
        raise ValueError('Completed population count mismatch')
    if suite in VIDEO_SUITES and (job['video_manifest'] != protocol['videos'][suite] or
            job['video_prompt_hashes'] != protocol['video_prompt_hashes'][suite] or
            done['population_estimates']['subset_identity'] != protocol['videos'][suite]['subset_identity']):
        raise ValueError('Video question/weight/prompt manifest changed')
    if suite in VIDEO_SUITES and 'scoring_numeric.jsonl' not in done['sha256']:
        raise ValueError('Missing saved numeric per-question correctness')
    tracker.unchanged()
    return done


def numerical_video_check(job, rows, layers=28):
    from evaluation.protocols.video_fastv_contract import VIDEO_CONTRACT, unpack_indices
    for ordinal, row in enumerate(rows):
        if row['index'] != ordinal or row.get('fused_w8_calls', 0) <= 0 or row.get('fused_int4_calls', 0):
            raise ValueError('Missing deployed W8 or request coverage')
        n, text, steps = row['original_input_visual_tokens'], row['input_text_tokens'], row['output_text_tokens']
        if (any(type(x) is not int for x in (n, text, steps)) or n <= 0 or text <= 0 or
                not 1 <= steps <= 256 or row['max_new_tokens'] != 256):
            raise ValueError('Invalid video token/generation counts')
        keep = n if job['method'] == 'baseline' else max(1, round(n * job['retention']))
        expected = [n] * layers if job['method'] == 'baseline' else [n] * 2 + [keep] * (layers - 2)
        if row['decoder_layer_visual_tokens'] != expected or row['input_visual_tokens'] != keep:
            raise ValueError('Incorrect video pruning budget')
        adaptation = row['video_adaptation']
        if (adaptation['output_reserve'] != 256 or adaptation['decoder_token_cap'] != 131072 or
                n != adaptation['adaptive_baseline_visual_tokens'] or n + text + 256 > 131072):
            raise ValueError('Video baseline geometry/output reserve changed')
        if job['method'] == 'fastv':
            if row.get('video_contract') != VIDEO_CONTRACT or row.get('selection_calls') != 1:
                raise ValueError('Video FastV must select exactly once globally')
            ids = unpack_indices(row['selected_positions'])
            visual = unpack_indices(row['selected_visual_ids'])
            if len(ids) != text + keep or len(visual) != keep:
                raise ValueError('Video selection receipt count mismatch')
            base = [text + v for v in expected]
            if len(row['cache_lengths_by_step']) != steps or any(
                    values != [n + step for n in base] for step, values in enumerate(row['cache_lengths_by_step'])):
                raise ValueError('Video KV cache growth mismatch')
        expected_cache = [text + value + steps - 1 for value in expected]
        if (row.get('final_kv_tokens_by_layer') != expected_cache or
                row.get('final_kv_bytes_by_layer') != [value * 4096 for value in expected_cache] or
                row.get('final_kv_bytes') != sum(expected_cache) * 4096):
            raise ValueError('Video final cache bytes/coverage mismatch')
        groups = adaptation['temporal_groups']
        if job['method'] == 'fastv' and (len(row.get('retained_visual_tokens_by_temporal_group', [])) != groups or
                sum(row['retained_visual_tokens_by_temporal_group']) != keep):
            raise ValueError('Missing temporal group retention coverage')
        if not all(math.isfinite(row[k]) and row[k] > 0 for k in ('model_seconds', 'request_seconds')):
            raise ValueError('Nonpositive model/request latency')
