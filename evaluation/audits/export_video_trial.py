"""Validate a completed diagnostic and return only curated, unscored evidence."""
import argparse
import json
import math
from pathlib import Path
import statistics

from evaluation.protocols import postquant_images as p, postquant_videos as v
from evaluation.protocols.postquant_images import require
from evaluation.protocols import video_trial as t
from evaluation.protocols.video_trial_profile import summarize

audit = p.audit
PROFILE_SOURCE = 'evaluation/protocols/video_trial_profile.py'

# EXP-020 and EXP-021 v1/v2 shared these exact files. Rebuild the old
# source map from the current dependencies so unrelated drift still fails.
PRE_PROFILE = {
    'evaluation/protocols/video_trial.py': '3ecd9805cd8b724d1a296aa11c3268bc1301d5e5e6847cdfc750309adb2d4e53',
    'evaluation/tests/check_video_trial.py': '2fdf8dc2cfe853600ce034305951136b767efd49533f170ea3fde49c143ea52f',
    'evaluation/audits/export_video_trial.py': '5487e18bbf8d9583732574695f49550e6c45146f002c8dadef5ff4ac854f3bab',
}


def previous_sources(current):
    return {key: PRE_PROFILE.get(key, value) for key, value in current.items() if key != PROFILE_SOURCE}


def expected_protocol(candidate, spec, *, historical=False):
    expected = t.protocol(candidate, v.screen(p.read(p.STATIC/'protocol.json')))
    # The prior lookahead pilot is a separate control, never a cost reference.
    if historical or (candidate == 'lookahead' and spec['sources'] != expected['sources']):
        expected['sources'] = previous_sources(expected['sources'])
    return expected


def positive(number):
    return type(number) in (float, int) and 0 < number < math.inf


def validate_inputs(data):
    require(set(data) == set(t.METHODS), 'Expected both input comparisons')
    for rows in data.values():
        require(len(rows) == len(t.FIXTURES), 'Incomplete CPU coverage')
        for row in rows:
            expected = row['reference']['identity']
            require(audit.HEX.fullmatch(expected) and expected == row['candidate']['identity'] and
                    all(positive(row[name]['stages']['total']) for name in t.ORDER[0]), 'CPU parity missing')


def validate_method(method, result, spec, limit):
    require(len(result['rounds']) == len(t.ORDER) and len(result['checks']) == len(t.FIXTURES)
            and all(positive(result[k]) for k in ('wall_seconds', 'setup_seconds', 'diagnostic_seconds')),
            'Incomplete paired trial')
    for i, check in enumerate(result['checks']):
        diff = check['max_abs']
        tol = .01 if spec['execution']['groups'] > 1 else 0.
        require(check['reference']['identity'] == check['candidate']['identity']
                and diff['positions'] == diff['mask'] == 0 and len(diff['features']) == 4
                and len(diff['logits']) == 2 and all(0 <= d < math.inf for d in diff['features']+diff['logits'])
                and (tol or max(diff['features']) == 0), 'Fixed parity evidence missing')
        for name in t.ORDER[0]:
            row = check[name]
            require(row['output_text_tokens'] == 2, 'Wrong fixed output')
            if i == 1:
                kernels = row['kernels']
                if PROFILE_SOURCE in spec['sources']:
                    for op in kernels['operators'].values():
                        require(op == summarize(op.get('rows')), 'Profiler summary drift')
                require(any(k.startswith('aten::_scaled_dot_product') and positive(value['calls'])
                            for k, value in kernels['operators'].items()) and
                        positive(kernels['transfers']['h2d_count']), 'Missing SDPA/transfer evidence')
    identities = None
    for pair in result['rounds']:
        require(set(pair) == set(t.ORDER[0]), 'Missing paired configuration')
        for window in pair.values():
            rows = window['rows']
            require(len(rows) == len(t.FIXTURES) and positive(window['seconds']), 'Incomplete natural EOS run')
            current = [row['identity'] for row in rows]
            require(identities is None or current == identities, 'Unpaired natural EOS answers')
            identities = current
            for row in rows:
                require(all(positive(row[key]) for key in ('request_seconds', 'ttft_seconds',
                        'cpu_seconds', 'host_peak_rss')) and 0 <= row['wait_seconds'] <= row['request_seconds'],
                        'Invalid timing or host memory')
    windows = [w['rows'] for pair in result['rounds'] for w in pair.values()]
    for rows in windows + [[c[name] for c in result['checks']] for name in t.ORDER[0]]:
        for row, case in zip(rows, spec['cases'], strict=True):
            n = case['original_input_visual_tokens']
            keep = n if method == 'baseline' else max(1, round(n*.1))
            require(row['input_visual_tokens'] == keep and 1 <= row['output_text_tokens'] <= 256 and
                    audit.HEX.fullmatch(row['identity']) and 0 < row['peak_allocated'] <= limit and
                    row['peak_allocated'] <= row['peak_reserved'] and positive(row['model_seconds']) and
                    (row['packed_calls'] == 0 if method == 'baseline' else row['packed_calls'] > 0),
                    'Packed, timing, retention or memory failure')


def read_completed(root, action):
    receipt = p.read(audit.safe(root, 'receipt.json'))
    expected = {'protocol.json', 'inputs.json', 'exit.json'}
    if action == 'pilot':
        expected.update({'device.json', 'arithmetic.json', 'baseline.json', 'fastv.json'})
        expected.update(f'{m}-fixed-{i}.json' for m in t.METHODS for i in range(len(t.FIXTURES)))
        expected.update(f'{m}-{i}-{name}.json' for m in t.METHODS for i, pair in enumerate(t.ORDER) for name in pair)
    require(receipt['action'] == action and set(receipt['files']) == expected, 'Incomplete evidence inventory')
    for path, value in receipt['files'].items():
        require(audit.sha(audit.safe(root, path)) == value, 'Trial evidence bytes changed')
    result = {key:p.read(root/(key+'.json')) for key in ('protocol', 'inputs', 'exit')}
    status = result['exit']
    require(status['status'] == 0 and 0 < status['elapsed'] <= status['seconds_allowed'] <= 3600
            and 0 < status['host_peak'] <= status['host_limit'], 'Failed or over-budget trial')
    spec = result['protocol']
    base = expected_protocol(spec['candidate'], spec)
    require(all(spec[k] == val for k, val in base.items()) and all(audit.HEX.fullmatch(spec[k])
            for k in ('preflight', 'bf16', 'w8', 'policy', 'parent_gate')), 'Trial protocol or source drift')
    validate_inputs(result['inputs'])
    if action == 'pilot':
        from evaluation.tests.check_video_trial import check_arithmetic
        from evaluation.protocols.video_fastv_contract import require_environment
        device = result['device'] = p.read(root/'device.json')
        require_environment(device['environment'], p.read(p.SMOKE/'gate.json')['environment'])
        require(device['limit'] == min(36*t.GIB, int(.9*device['total'])) and
                0 < status['device_peak_sampled'] < .9*device['total'], 'Device limit drift')
        for method in t.METHODS:
            data = result[method] = p.read(root/(method+'.json'))
            validate_method(method, data, spec, device['limit'])
            for i, check in enumerate(data['checks']):
                require(check == p.read(root/f'{method}-fixed-{i}.json'), 'Fixed evidence changed')
            for i, pair in enumerate(data['rounds']):
                for name, value in pair.items():
                    require(value == p.read(root/f'{method}-{i}-{name}.json'), 'Timing receipt changed')
        records = p.read(root/'arithmetic.json')
        case = spec['cases'][1]
        check = check_arithmetic(records, list(records), spec['execution']['chunk'],
                                 case['input_text_tokens']+case['original_input_visual_tokens'])
        require(check == result['fastv']['checks'][1]['arithmetic'], 'W8 shape receipt drift')
    result['evidence'] = receipt['files']
    return result


def distribution(values):
    return dict(count=len(values), minimum=min(values), maximum=max(values), median=statistics.median(values),
                stdev=statistics.stdev(values) if len(values) > 1 else 0.)


def summary(result):
    comparisons = {}
    for method in t.METHODS:
        rounds = result[method]['rounds']
        method_summary = dict(paired_speedup=distribution(
            [r['reference']['seconds']/r['candidate']['seconds'] for r in rounds]))
        for name in t.ORDER[0]:
            windows = [r[name] for r in rounds]
            rows = [row for window in windows for row in window['rows']]
            method_summary[name] = dict(
                fresh_unscored_per_gpu_hour=distribution([3600*len(w['rows'])/w['seconds'] for w in windows]),
                **{k:distribution([r[k] for r in rows]) for k in
                   ('request_seconds', 'serial_service_seconds', 'ttft_seconds', 'model_seconds',
                    'wait_seconds', 'cpu_seconds', 'peak_allocated', 'peak_reserved', 'host_peak_rss')})
        for key in ('peak_allocated', 'peak_reserved'):
            method_summary[key+'_delta_gib'] = (method_summary['candidate'][key]['maximum'] -
                                               method_summary['reference'][key]['maximum'])/t.GIB
        method_summary['by_fixture'] = []
        for i, (suite, index) in enumerate(t.FIXTURES):
            by_side = {}
            for name in t.ORDER[0]:
                rows = [pair[name]['rows'][i] for pair in rounds]
                by_side[name] = {k:distribution([r[k] for r in rows]) for k in
                                 ('request_seconds', 'ttft_seconds', 'model_seconds', 'peak_allocated')}
            method_summary['by_fixture'].append(dict(suite=suite, source_index=index, **by_side))
        comparisons[method] = method_summary
    return comparisons


def verify(folder):
    manifest = p.read(audit.safe(folder, 'manifest.json'))
    path = audit.safe(folder, 'trial.json')
    require(set(x.name for x in folder.iterdir()) == {'manifest.json', 'trial.json'} and
            manifest['contract'] == t.CONTRACT and path.stat().st_size == manifest['bytes'] <= audit.MAX_FILE
            and audit.sha(path) == manifest['sha256'], 'Trial transfer integrity failed')
    report = p.read(path)
    require(report['protocol']['contract'] == t.CONTRACT and report['protocol']['quality_pass'] is False
            and report['summary'] == summary(report), 'Trial summary mismatch')
    return report


def export(root):
    result = read_completed(root, 'pilot')
    result['summary'] = summary(result)
    data = audit.curate(result)
    data['protocol']['candidate'] = result['protocol']['candidate']
    encoded = audit.encode(data)
    require(len(encoded) <= audit.MAX_FILE, 'Trial report exceeds size limit')
    out = p.ROOT/'reports/video_trials'/audit.default_bundle_name(root)
    out.mkdir(parents=True, exist_ok=False)
    path = out/'trial.json'
    with path.open('xb') as stream:
        stream.write(encoded)
    t.write(out/'manifest.json', dict(contract=t.CONTRACT, bytes=len(encoded), sha256=audit.sha(path)))
    verify(out)
    return out


def main():
    from evaluation.runners.run_video_trial import bound_name
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=('export', 'verify'))
    parser.add_argument('name')
    args = parser.parse_args()
    if args.action == 'verify':
        print(json.dumps(verify(Path(args.name))['summary'], indent=2))
    else:
        print(export(bound_name(args.name)))


if __name__ == '__main__':
    main()
