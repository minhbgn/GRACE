"""Frozen single-image development subsets; no model loading or image decoding."""
import hashlib
import json
import re
from collections import defaultdict


def identity(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def present(value):
    if isinstance(value, dict):
        return bool(value.get('bytes'))
    return isinstance(value, (bytes, bytearray)) and bool(value)


def single_image_mmmu(row):
    # Match collect_images: unique referenced images, then image_1 fallback.
    indices = {int(i) for i in re.findall(r'<image\s+(\d+)\s*>', str(row.get('question', '')), re.IGNORECASE)}
    count = sum(present(row.get('image_' + str(idx))) for idx in indices)
    return (count or int(present(row.get('image_1')))) == 1


def choose_subset(suite, source, eligible, count, seed):
    if not 1 <= count <= 128:
        raise ValueError('Pilot requires 1..128 sampling units per suite')
    groups = defaultdict(list)
    for index in eligible:
        key = int(source[index][0][0]) % 1_000_000 if suite == 'mmbench' else index
        groups[key].append(index)
    if len(groups) < count:
        raise ValueError(f'{suite}: fewer eligible sampling units than requested')
    keys = sorted(groups, key=lambda key: identity([seed, suite, key]))[:count]
    indices = sorted(i for key in keys for i in groups[key])
    if suite == 'mmbench':
        for key in keys:
            if key not in {int(source[i][0][0]) for i in groups[key]}:
                raise ValueError('MMBench circular group lacks its base rotation')
    if len(indices) > 4 * count:
        raise ValueError(f'{suite}: pilot row budget exceeds four rows per unit')
    return dict(source_count=len(source), source_identity=identity(source),
                eligible_rows=len(eligible), eligible_units=len(groups), units=count,
                indices=indices, count=len(indices),
                sample_identity=identity(sorted([source[i] for i in indices], key=str)))


def build_pilot(count, seed, suites):
    from evaluation.runners.run_local_development import source_samples, suite_args, read
    from evaluation.audits.summarize_constrained_evals import EXPECTED
    from pathlib import Path
    import pyarrow.parquet as pq
    result = {}
    for suite in suites:
        source = source_samples(suite)
        if len(source) != EXPECTED[suite]:
            raise ValueError(f'{suite}: source population changed')
        args = suite_args(suite)
        if suite == 'scienceqa':
            problems = read(args.problems)
            eligible = [i for i, (key, _) in enumerate(source) if problems[key[0]].get('image')]
        elif suite in ('hallusionbench', 'mmmu'):
            pattern = '*/validation-*.parquet' if suite == 'mmmu' else '*.parquet'
            flags = []
            for path in sorted(Path(args.data_dir).glob(pattern)):
                parquet = pq.ParquetFile(path)
                columns = ([k for k in parquet.schema_arrow.names if k == 'question' or k.startswith('image_')]
                           if suite == 'mmmu' else ['image'])
                for batch in parquet.iter_batches(batch_size=32, columns=columns):
                    flags.extend(single_image_mmmu(row) if suite == 'mmmu' else present(row['image'])
                                 for row in batch.to_pylist())
            if len(flags) != len(source):
                raise ValueError(f'{suite}: eligibility/source alignment mismatch')
            eligible = [i for i, yes in enumerate(flags) if yes]
        else:
            eligible = list(range(len(source)))
        result[suite] = choose_subset(suite, source, eligible, count, seed)
    return dict(version=1, seed=seed, units_per_suite=count, suites=result,
                max_scored_requests=2 * sum(s['count'] for s in result.values()))


def select_rows(args, rows):
    """Opt-in selection in original dataset order; legacy limits stay unchanged."""
    value = getattr(args, 'subset_indices', None)
    if value is None:
        return rows[:args.limit] if args.limit > 0 else rows
    if args.limit:
        raise ValueError('Subset indices and prefix limit are mutually exclusive')
    indices = json.loads(value)
    if (not isinstance(indices, list) or not indices or
            any(type(i) is not int for i in indices) or
            indices != sorted(set(indices)) or indices[0] < 0 or indices[-1] >= len(rows)):
        raise ValueError('Invalid frozen subset indices')
    return [rows[i] for i in indices]


def mmbench_subset_metadata(rows, metadata):
    """Require all supplied rotations for every selected base question."""
    chosen = {int(row['index']) for row in rows}
    bases = {index % 1_000_000 for index in chosen}
    required = {index for index in metadata if index % 1_000_000 in bases}
    if chosen != required:
        raise ValueError('Incomplete MMBench pilot circular groups')
    return {index: metadata[index] for index in required}


def pilot_score_scope(suite, summary):
    summary['evaluation_population'] = 'single_image_development_subset'
    summary['primary_metric'] = {
        'hallusionbench': 'rule_aAcc_single_image_pilot',
        'scienceqa': 'accuracy_single_image_pilot',
        'mmstar': 'overall_accuracy_single_image_pilot',
    }.get(suite, summary['primary_metric'] + '__single_image_pilot')
    return summary


def validate_execution(job, telemetry):
    if job.get('w8_runtime') != 'packed' or any(t.get('fused_w8_calls', 0) <= 0 for t in telemetry):
        raise ValueError('Pilot requires actual packed W8 calls for every scored request')
    for row in telemetry:
        original = row['original_input_visual_tokens']
        if original <= 0:
            raise ValueError('Pilot contains a question without image tokens')
        layers = row['decoder_layer_visual_tokens']
        retained = original if job['method'] == 'baseline' else max(1, round(original * .5))
        boundary = job['policy']['fastv_score_layer'] + 1
        expected = ([original] * len(layers) if job['method'] == 'baseline' else
                    [original] * boundary + [retained] * (len(layers) - boundary))
        if not layers or layers != expected or row['input_visual_tokens'] != retained:
            raise ValueError('Pilot control/static pruning budget differs from frozen policy')


def run_paired_jobs(jobs, run_job, completion):
    """One GPU, stop dispatch after first failed job or truncated answer."""
    for job in jobs:
        failure = run_job(job)
        if failure:
            return [failure]
        if completion(job)['output_cutoffs']:
            return ['Pilot stopped for cutoff review after ' + job['suite'] + '/' + job['method']]
    return []
