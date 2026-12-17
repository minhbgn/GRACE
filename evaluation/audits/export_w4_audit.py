"""Read the November W4 catalog and export its pinned completions without inference."""
import argparse
import collections
import datetime as dt
import gzip
import hashlib
import json
import math
from pathlib import Path
import statistics
import sys
import tempfile

if __package__ in (None, ''):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from evaluation.audits import export_run_audit as audit
from evaluation.audits.export_postquant_static import curate, numeric_shards

EXP = Path('experiments/qat_int4_token_reduction_576_seed42')
CATALOG = Path('evaluation/protocols/result_catalog.json')
METRICS = EXP / 'reports/metrics'
FULL = METRICS / 'completed_analysis_20261125.json'
TIMES = METRICS / 'timing_analysis_20261125.json'
PINS = {
    CATALOG: '5462c2661c26f2e3d9f4a56c1d5456f894e1ddacbc7a930bd58babdfd1904b75',
    FULL: '50dc2402a91ca0869c9eb10e31250939df68a89b81602057962355c9c772c4b7',
    TIMES: 'b6ed50b66d47394508da1060019f4c61c05bacac39d3a653a3ab2a5c3d898162',
}
TIMING = EXP / 'outputs/videomme_timing50_seed42_phased_20261123'
FIELDS = set('''index original_input_visual_tokens input_visual_tokens input_text_tokens
 output_text_tokens vision_and_embedding_seconds reduction_seconds prefill_seconds
 decode_seconds decoder_seconds model_seconds peak_gpu_allocated_bytes fused_int4_calls
 fixed_output_profile_tokens max_new_tokens actual_retention final_kv_tokens
 retention_vs_original_policy'''.split())
GEOMETRY = set('''applied original_policy_visual_tokens adaptive_baseline_visual_tokens
 original_height original_width adaptive_baseline_height adaptive_baseline_width
 exact_text_tokens output_reserve decoder_token_cap temporal_groups requested_retention'''.split())
CLOCKS = ('request_seconds', 'preprocess_seconds', 'staging_seconds', 'generate_call_seconds')
SHARED = ('mmbench', 'ai2d', 'seedbench_img', 'mmstar')
CONFIGS = ('baseline_r100', 'resolution_r050', 'uniform_r050', 'merge_r050')


def require(ok, detail):
    if not ok:
        raise ValueError(detail)


def inventory(evidence):
    catalog, full, timing = (evidence.read(k, PINS[k]) for k in (CATALOG, FULL, TIMES))
    rows = full['jobs']
    selected = catalog['selections']
    require(len(rows) == len(selected) == 120 and sum(r['count'] for r in rows) == 337000,
            'Incomplete frozen W4 catalog')
    require(timing['full_analysis_sha256'] == PINS[FULL] and len(timing['rows']) == 10
            and timing['sample_questions'] == 50, 'Wrong W4 timing report')
    for r in rows:
        entry = selected[r['suite'] + '/' + r['config']]
        require(Path(entry['directory']) / 'COMPLETE.json' == EXP / r['marker']
                and entry['marker_sha256'] == r['marker_sha256'], 'Catalog/summary mismatch')
    return full, timing


def records(path):
    with path.open('rb') as f:
        for line in f:
            require(len(line) <= 2 * 1024**2, f'Oversized row in {path.name}')
            yield json.loads(line)


def numbers(row, keys):
    values = {k: row[k] for k in keys if k in row and row[k] is not None}
    require(all(isinstance(x, (int, float)) and math.isfinite(x) for x in values.values()),
            'Invalid numeric telemetry')
    return values


def traces(paths, done, reference, sample=None):
    """Read one cell at a time. Never return generated IDs, private scores or media."""
    stream = records(paths['telemetry.jsonl'])
    is_timing = sample is not None
    if is_timing:
        pairs = zip(stream, records(paths['timing.jsonl']), sample, strict=True)
    else:
        pairs = ((r, None, None) for r in stream)
    totals, maxima = collections.Counter(), collections.Counter()
    profiles = []
    count = caps = 0
    for i, (r, timing, item) in enumerate(pairs):
        require(r['index'] == i and r['fused_int4_calls'] > 0 and
                r['decoder_layer_visual_tokens'] == [r['input_visual_tokens']] * 28 and
                0 < r['output_text_tokens'] == len(r['generated_token_ids']) <= 256 and
                r['model_seconds'] > 0, f'Invalid W4 trace at {i}')
        t = numbers(r, FIELDS)
        t['decoder_layer_visual_tokens'] = r['decoder_layer_visual_tokens']
        profile = r['fixed_output_profile_seconds']
        require(isinstance(profile, list) and all(type(x) in (int, float) and 0 < x < math.inf
                                                for x in profile), 'Bad profile')
        t['fixed_output_profile_seconds'] = profile
        if profile:
            profiles.append(sum(profile) / len(profile))
        t['non_eos_end'] = r['generated_token_ids'][-1] != 151645
        caps += t['non_eos_end']
        if 'video_adaptation' in r:
            t['video_adaptation'] = numbers(r['video_adaptation'], GEOMETRY)
        if is_timing:
            require(timing['id'] == item['id'] and timing['index'] == i and
                    math.isclose(timing['request_seconds'], sum(timing[k] for k in CLOCKS[1:])),
                    f'Timing sample mismatch at {i}')
            t.update(numbers(timing, CLOCKS))
            t['expansion_weight'] = numbers(item, ['expansion_weight'])['expansion_weight']
            duration, quintile = item['stratum'].split('_q')
            t['stratum'] = ['short', 'medium'].index(duration) * 5 + int(quintile)
            for key in ('model', 'request'):
                totals['expanded_' + key] += t[key + '_seconds'] * t['expansion_weight']
        for k, v in done['telemetry'].items():
            if isinstance(v, dict) and 'total' in v:
                totals[k] += r[k]
                maxima[k] = max(maxima[k], r[k])
        count += 1
        yield t
    require(count == done['count'] and caps == done['output_cutoffs'], 'Coverage or cutoff mismatch')
    for k, peak in maxima.items():
        stats = done['telemetry'][k]
        for field, value in [('total', totals[k]), ('mean', totals[k] / count), ('max', peak)]:
            require(math.isclose(value, stats[field], abs_tol=1e-7), f'Bad {field} {k}')
    if is_timing:
        for k in ('model', 'request'):
            require(math.isclose(totals['expanded_' + k], reference[k]['full_seconds']),
                    f'Wrong timing projection for {k}')
    else:
        require(math.isclose(totals['model_seconds'], reference['model_seconds_sum'])
                and len(profiles) == 3 and math.isclose(sum(profiles) / 3, reference['fixed_32_seconds']),
                'W4 time differs from published summary')


def collect_cell(evidence, r, save, sample=None):
    timing = sample is not None
    suite = 'videomme' if timing else r['suite']
    config = r['config']
    prefix = ('timing50/' if timing else 'qat_w4/' + suite + '/') + config
    marker = EXP / r['marker']
    done = evidence.read(marker, r['marker_sha256'])
    attempt = marker.parent / audit.component(done['attempt'])
    require(attempt == EXP / r['attempt'] and done['count'] == (50 if timing else r['count']),
            f'Attempt or count mismatch: {prefix}')
    if not timing:
        require(all(done[k] == r[k] for k in ('sample_identity', 'score_percent', 'output_cutoffs')),
                f'Score or identity mismatch: {prefix}')
    paths = {}
    for name, digest in done['sha256'].items():
        require(audit.HEX.fullmatch(digest), 'Invalid completion digest')
        paths[name] = evidence.check(attempt / audit.component(name), digest)
    names = ('job.json', 'validated.json', 'runtime.json', 'exit.json')
    require(set(names) | {'telemetry.jsonl'} <= paths.keys(), f'Incomplete receipts: {prefix}')
    docs = {name: evidence.read(attempt / name, done['sha256'][name]) for name in names}
    job, runtime = docs['job.json'], docs['runtime.json']
    method, ratio = config.rsplit('_r', 1)
    require((job['model'], job['suite'], job['method'], job['retention']) ==
            ('qat_w4', suite, method, int(ratio) / 100) and job['limit'] is None and
            runtime['converted_modules'] == 196 and runtime['integer_codes_verified'] and
            docs['exit.json']['returncode'] == 0 and
            all(done[k] == v for k, v in docs['validated.json'].items()), f'Invalid evidence: {prefix}')
    if timing:
        require('timing.jsonl' in paths and job['subset_sha256'] == sample['sha256']
                and job['policy'] == sample['policy'] and job['execution'] == sample['execution'],
                f'Unbound timing evidence: {prefix}')
    else:
        require(job['policy'] == r['policy'], f'Policy mismatch: {prefix}')
        if 'resume_provenance' in job:
            root = marker.parents[3]
            for key, name in [('model', 'qat_w4/model_provenance.json'),
                              ('dataset', f'datasets/{suite}.json'), ('protocol', 'protocol.json')]:
                require(evidence.files[str(root / name)]['sha256'] == job['resume_provenance'][key],
                        f'Provenance mismatch: {prefix}/{key}')
    for name, doc in dict(docs, **{'completion.json': done}).items():
        save(prefix + '/' + name, audit.encode(curate(doc)))
    stream = traces(paths, done, r, sample['samples'] if timing else None)
    for name, data in numeric_shards(stream, prefix + '/telemetry'):
        save(name, data)


def metadata(evidence, full, timing, save):
    # Repaired and original protocols have different code maps. Preserve each separately.
    roots = collections.defaultdict(set)
    for r in full['jobs']:
        roots[(EXP / r['marker']).parents[3]].add(r['suite'])
    sample = evidence.read(TIMING / 'subset.json', timing['subset_sha256'])
    require(len(sample['samples']) == len({s['video_id'] for s in sample['samples']}) == 50,
            'Wrong timing sample size')
    protocol = evidence.read(TIMING / 'protocol.json', timing['protocol_sha256'])
    require(protocol['subset_sha256'] == timing['subset_sha256'], 'Timing subset drift')
    pins = {TIMING: timing['protocol_sha256'], TIMING / 'reference': protocol['reference_protocol_sha256'],
            EXP / 'outputs/original/full': full['original_protocol_sha256'],
            EXP / 'outputs/video_recovery_scheduler/full': full['recovery_protocol_sha256']}
    roots[TIMING / 'reference'].add('videomme')
    roots[TIMING] = set()
    for root, suites in roots.items():
        prefix = 'provenance/' + root.relative_to(EXP / 'outputs').as_posix()
        data = evidence.read(root / 'protocol.json', pins.get(root))
        if 'source_protocol_sha256' in data:
            require(data['source_protocol_sha256'] == full['original_protocol_sha256'],
                    'Wrong original protocol reference')
        save(prefix + '/protocol.json', audit.encode(curate(data)))
        names = [f'datasets/{s}.json' for s in sorted(suites)]
        if suites:
            names.append('qat_w4/model_provenance.json')
        if root.parent.name == 'original':
            names.append('datasets/image_assets.json')
        if root.name == 'full' and root.parent.name != 'original':
            names.append('parallel_implementation.json')
        for name in names:
            save(prefix + '/' + name, audit.encode(curate(evidence.read(root / name))))
    return dict(samples=sample['samples'], sha256=timing['subset_sha256'],
                policy=protocol['policy'], execution=protocol['execution'])


def comparison(report, key):
    """Restore the relative identifiers from the two hash-pinned public summaries."""
    result = curate(report)
    for source, row in zip(report[key], result[key], strict=True):
        for field in ('config', 'origin', 'marker', 'attempt'):
            if field in source:
                row[field] = source[field]
    return audit.encode(result)


def review(bundle, full, timing):
    """Reconcile the returned traces before summarizing the shared image populations."""
    audit.verify(bundle)
    groups = collections.defaultdict(list)
    for item in full['jobs'] + timing['rows']:
        config = item['config']
        suite = item.get('suite')
        cell = bundle / 'qat_w4' / suite / config if suite else bundle / 'timing50' / config
        count = 0
        model = request = 0.
        for shard in sorted(cell.glob('telemetry-*.jsonl.gz')):
            with gzip.open(shard) as stream:
                for r in map(json.loads, stream):
                    require(r['index'] == count, f'Trace order mismatch: {cell}')
                    count += 1
                    model += r['model_seconds'] * (1 if suite else r['expansion_weight'])
                    if not suite:
                        request += r['request_seconds'] * r['expansion_weight']
                    if suite in SHARED and config in CONFIGS:
                        n = r['original_input_visual_tokens']
                        bucket = '1-192' if n <= 192 else '193-384' if n <= 384 else '385-576'
                        require(0 < n <= 576, 'Unexpected shared image size')
                        groups[config, 'all'].append(r['model_seconds'])
                        if r['output_text_tokens'] == 2:
                            groups[config, bucket].append(r['model_seconds'])
        require(count == item.get('count', 50), f'Coverage mismatch: {cell}')
        expected = item['model_seconds_sum'] if suite else item['model']['full_seconds']
        require(math.isclose(model, expected), f'Model time mismatch: {cell}')
        if not suite:
            require(math.isclose(request, item['request']['full_seconds']), 'Request time mismatch')
    return groups


def export(repo, max_total):
    evidence = audit.Evidence(repo)
    full, timing = inventory(evidence)
    destination = audit.safe(repo, 'reports/run_audits')
    destination.mkdir(parents=True, exist_ok=True)
    stamp = dt.datetime.now(dt.timezone.utc).strftime('%Y%m%dT%H%M%S_%fZ')
    output = destination / ('qat_w4_catalog_' + stamp)
    checkout = audit.checkout_identity(repo)
    with tempfile.TemporaryDirectory(dir=destination) as tmp:
        stage = Path(tmp) / 'bundle'
        stage.mkdir()
        files, total = {}, 0

        def save(name, data):
            nonlocal total
            total += len(data)
            require(len(data) <= audit.MAX_FILE and total <= max_total, f'Size guard: {name}')
            path = audit.safe(stage, name)
            path.parent.mkdir(parents=True, exist_ok=True)
            with path.open('xb') as f:
                f.write(data)
            files[name] = dict(bytes=len(data), sha256=hashlib.sha256(data).hexdigest())

        sample = metadata(evidence, full, timing, save)
        for r in full['jobs']:
            collect_cell(evidence, r, save)
        for r in timing['rows']:
            collect_cell(evidence, r, save, sample)
        save('comparison.json', comparison(full, 'jobs'))
        save('timing_comparison.json', comparison(timing, 'rows'))
        sources = []
        for item in full['source_checks']:
            path = audit.safe(repo, item['file'])
            current = audit.sha(path) if path.is_file() else None
            sources.append(dict(item, current_sha256=current, matches=current == item['sha256']))
        save('audit.json', audit.encode(dict(kind='historical_w4_catalog', checkout_at_export=checkout,
             source_files_at_export=sources, scored_requests=sum(r['count'] for r in full['jobs']),
             timing_requests=50 * len(timing['rows']),
             completion_artifact_hashes_verified_on_export_machine=True, raw_predictions_included=False,
             original_model_and_dataset_bytes_rehashed=False, independent_rescoring_possible=False,
             quality_pass=False)))
        save('README.md', b'W4 November catalog. See audit.json and comparison.json. Timing50 is separate.\n'
             b'Only transferred payloads can be verified locally. Source drift is recorded.\n')
        evidence.unchanged()
        manifest = audit.encode(dict(schema=audit.SCHEMA, files=files, created_utc=stamp,
            exporter_sha256=audit.sha(Path(__file__)), original_files_verified=evidence.files))
        require(len(manifest) <= audit.MAX_FILE and total + len(manifest) <= max_total, 'Manifest size guard')
        (stage / 'manifest.json').write_bytes(manifest)
        audit.verify(stage)
        require(not output.exists() and not output.is_symlink(), 'Output exists')
        stage.rename(output)
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='action', required=True)
    commands.add_parser('plan', help='Check local catalog and archives without reading raw results')
    check = commands.add_parser('review', help='Verify a returned W4 bundle against the frozen totals')
    check.add_argument('bundle', type=Path)
    run = commands.add_parser('export', help='Run manually on the machine holding the frozen outputs')
    run.add_argument('--max-total-mib', type=int, default=48, choices=range(1, 129), metavar='1..128')
    args = parser.parse_args()
    if args.action == 'review':
        groups = review(args.bundle, *inventory(audit.Evidence(audit.ROOT)))
        print('Matched all 120 full and 10 timing totals. Length bins restrict outputs to two tokens.')
        print('config,original_visual,count,mean_ms,median_ms,p95_ms')
        for (config, bucket), values in sorted(groups.items()):
            values.sort()
            stats = statistics.mean(values), statistics.median(values), values[math.ceil(.95 * len(values)) - 1]
            print(config, bucket, len(values), *(round(x * 1000, 3) for x in stats), sep=',')
        return
    if args.action == 'plan':
        full, timing = inventory(audit.Evidence(audit.ROOT))
        print('Frozen W4 selections by directory:', dict(collections.Counter(
            r['marker'].split('/')[1] for r in full['jobs'])))
        print('337000 scored requests plus', len(timing['rows']) * 50, 'separate timing requests')
        print('Raw artifacts have not been checked.')
        return
    result = export(audit.ROOT, args.max_total_mib * 1024**2)
    print('Verified bundle:', result.relative_to(audit.ROOT))
    print('Manifest SHA-256:', audit.sha(result / 'manifest.json'))


if __name__ == '__main__':
    main()
