"""Full single-image A1 follow-up. Keep both smoke gate source sets immutable."""
import gzip
import json
import math
from pathlib import Path

from evaluation.audits import export_run_audit as audit
from evaluation.paths import GRACE_ROOT as ROOT
from evaluation.protocols.postquant_static import IMAGE_SUITES, read
from evaluation.runners.run_lmms_matrix import digest

CONTRACT = 'postquant_images_v1'
EXP = ROOT / 'experiments/qat_w8a16_fastv_576_seed42'
SMOKE = ROOT / 'reports/run_audits/postquant_image_smoke_20261213T065659Z_2FzJyq'
STATIC = ROOT / 'reports/run_audits/postquant_static_004_20261213T050159_935831Z'
ORIGINAL = EXP / 'outputs' / SMOKE.name
METHODS = ('dynamic_fastv', 'dart', 'sparsevlm_fixed', 'sparsevlm')
# Start the largest suites first. One FIFO queue, independent of available devices.
COUNTS = dict(seedbench_img=14233, mmbench=4329, ai2d=3088, scienceqa=2017,
              mmstar=1500, hallusionbench=951, mmmu=877)
CELLS = [(suite, method) for suite in COUNTS for method in METHODS]
RECEIPTS = {
    SMOKE: '7c54a101c9956a1f4c15f7a321de1cf082888ca814f364a04183f59c28a8375c',
    STATIC: '47b3b891325159c63d71376630a89986eafbbe1d92907af86722d667302f6520',
}


def require(ok, message):
    if not ok:
        raise ValueError(message)


FOLLOWUP_CONTRACT = 'postquant_bf16_w8_retention_v1'
FOLLOWUP = ('baseline', 'fastv', *METHODS)


def ratio_tag(ratio):
    # Preserve fractional percentages without collisions from integer rounding.
    from decimal import Decimal
    percent = format(Decimal(str(ratio)) * 100, 'f')
    whole, _, fraction = percent.partition('.')
    fraction = fraction.rstrip('0')
    return 'r' + whole.zfill(3) + ('p' + fraction if fraction else '')


def arm(frozen, method):
    if 'retention' in frozen and method == 'baseline':
        return 'released_bf16', 1., None
    return 'qat_w8', frozen.get('retention', .5), 'packed'


def check_arm(job, frozen):
    model, ratio, runtime = arm(frozen, job['method'])
    require((job['model'], job['retention'], job['w8_runtime']) == (model, ratio, runtime),
            'Model, runtime or retention differs from protocol')
    if 'retention' in frozen:
        require(job['method'] in FOLLOWUP and job['model_path'] == frozen['model_paths'][model]
                and job['policy'] == frozen['policy'], 'Unexpected follow-up arm or model path')


def cell(suite, method, frozen=None):
    if frozen and 'retention' in frozen:
        model, ratio, _ = arm(frozen, method)
        return Path(model) / suite / (method + '_' + ratio_tag(ratio))
    return Path('qat_w8') / suite / (method + ('_r100' if method == 'baseline' else '_r050'))


def sources(*, followup=False):
    names = set(read(SMOKE / 'protocol.json')['code'])
    for file in ['gate.json', 'feature_reduction_gate.json']:
        names.update(read(SMOKE / file)['source_identity'])
    names.update(['evaluation/protocols/joint_recovery.py',
                  'evaluation/audits/joint_sensitivity.py',
                  'evaluation/protocols/postquant_images.py',
                  'evaluation/protocols/postquant_static.py',
                  'evaluation/audits/rescore_saved_protocols.py',
                  'evaluation/runners/run_postquant_images.py',
                  'evaluation/workers/postquant_images.py',
                  'evaluation/workers/video_runtime.py',
                  'evaluation/protocols/video_representative.py',
                  'evaluation/audits/export_postquant_images.py',
                  'evaluation/audits/export_postquant_static.py'])
    names.update(str((EXP / name).relative_to(ROOT)) for name in ('experiment.json', 'feature_reduction.json'))
    if followup:
        names.add('evaluation/protocols/retention_images.py')
    return {name: audit.sha(ROOT / name) for name in sorted(names)}


def sparse_rank(event, method, before):
    """Accept legacy measured ranks or explicit omission only for fixed budgets."""
    if event.get('priority_rank_computed') is False:
        require(method == 'sparsevlm_fixed' and 'priority_rank' not in event,
                'Only fixed-budget ranking can omit matrix rank')
        return None
    rank = event.get('priority_rank')
    require(type(rank) is int and 0 <= rank <= before, 'Missing or invalid priority rank')
    return rank


def validate_trace(method, t, index, retention=.5, *, dense=False):
    n, text, steps = (t[k] for k in ('original_input_visual_tokens', 'input_text_tokens', 'output_text_tokens'))
    require(t['index'] == index and 0 < n <= 576 and text > 0 and 0 < steps <= 256
            and t['max_new_tokens'] == 256 and t['fused_int4_calls'] == 0
            and (method == 'baseline' and t['fused_w8_calls'] == 0 if dense else t['fused_w8_calls'] > 0),
            'Invalid image, index, generation or packed execution')
    require(len(t['fixed_output_profile_seconds']) == (3 if index < 3 else 0)
            and t['fixed_output_profile_tokens'] == 32, 'Profile coverage changed')
    require(all(math.isfinite(v) and v > 0 for v in [t['model_seconds'], t['peak_gpu_allocated_bytes'],
            *t['fixed_output_profile_seconds']]), 'Invalid timing or memory')
    layers = [n] * 28
    target = max(1, round(n * retention))
    if method in ('dynamic_fastv', 'fastv'):
        layers[2:] = [target] * 26
    elif method != 'baseline':
        schedule = [1, 5, 14] if method == 'sparsevlm' else [1]
        events = t['selection_events']
        require(t['method_variant'] == method and t['method_config']['retention'] == retention and
                [e['score_layer'] for e in events] == schedule, 'Unexpected selection schedule')
        for event, layer in zip(events, schedule):
            before = layers[layer]
            if method == 'dart':
                pivots = len(event['pivot_positions'])
                ni = len(event['image_pivot_positions'])
                quota = math.floor(before * retention / pivots)
                after = min(before, ni + pivots * quota)
                require(event['per_pivot_quota'] == quota and ni == min(4, before)
                        and sum(event['actual_quotas']) + ni == after, 'Wrong DART quota')
            else:
                rank = sparse_rank(event, method, before)
                drop = before - target if method == 'sparsevlm_fixed' else min(before - 1, math.floor((1 - retention) * (before - rank)))
                recycle = min(drop, math.floor(drop * .3) + 1) if method == 'sparsevlm' else 0
                clusters = min(recycle, math.floor(recycle * .1) + 1)
                after = before - drop + clusters
                require(event['deleted_visual_tokens'] == drop and
                        event['recycled_source_tokens'] == recycle and event['recycled_clusters'] == clusters,
                        'Wrong SparseVLM budget or recycling')
            members = [i for group in event['visual_lineage'] for i in group]
            anchors = event['anchor_original_positions']
            require(len(event['visual_lineage']) == after and all(event['visual_lineage'])
                    and len(members) == len(set(members)) and len(anchors) == after + text
                    and anchors == sorted(set(anchors)) and event['input_tokens'] == before + text
                    and event['output_tokens'] == after + text, 'Invalid alignment or visual lineage')
            layers[layer + 1:] = [after] * (27 - layer)
        require(t['decoder_layer_tokens'] == [v + text for v in layers], 'Wrong layer sizes')
    require(t['decoder_layer_visual_tokens'] == layers and t['input_visual_tokens'] == layers[-1],
            'Incorrect physical visual budget')
    work = sum(layers) + 28 * text
    replay = 0
    if method != 'baseline':
        require(math.isfinite(t['selector_seconds']) and t['selector_seconds'] >= 0,
                'Invalid selector timing')
        dynamic = method == 'dynamic_fastv'
        calls = steps if dynamic else 3 if method == 'sparsevlm' else 1
        require(t['selection_calls'] == calls, 'Missing selection events')
        history = [[0 if dynamic else v + text + step for v in layers] for step in range(steps)]
        require(t['cache_lengths_by_step'] == history and t['final_kv_tokens_by_layer'] == history[-1],
                'Incorrect cache lengths')
        ids = t['retained_original_visual_ids']
        require(len(ids) == layers[-1] and ids == sorted(set(ids)) and 0 <= ids[0] <= ids[-1] < n,
                'Invalid retained visual IDs')
        if dynamic:
            vectors = [[v + text + step for v in layers] for step in range(steps)]
            selections = t['retained_original_visual_ids_by_step']
            require(t['decoder_layer_tokens_by_step'] == vectors and t['final_kv_bytes'] == 0
                    and len(selections) == steps and selections[-1] == ids and
                    all(len(s) == target and s == sorted(set(s)) and 0 <= s[0] <= s[-1] < n for s in selections)
                    and t['reentered_visual_tokens_by_step'] == [0] + [
                        len(set(b) - set(a)) for a, b in zip(selections, selections[1:])],
                    'Invalid dynamic prefix replay')
            replay = sum(map(sum, vectors[1:]))
    require(t['decoder_token_layer_workload'] == work + (replay if method == 'dynamic_fastv' else 28 * (steps - 1))
            and t['decode_recompute_token_layer_workload'] == replay, 'Decoder workload mismatch')


def controls(suite):
    """Read only comparable numeric inputs from the verified static packet."""
    for shard in sorted((STATIC / cell(suite, 'baseline')).glob('telemetry-*.jsonl.gz')):
        with gzip.open(shard, 'rt') as stream:
            for line in stream:
                t = json.loads(line)
                yield t['index'], t['original_input_visual_tokens'], t['input_text_tokens']


def validate_job_trace(job, t, index):
    validate_trace(job['method'], t, index, job['retention'], dense=job['model'] == 'released_bf16')


def validate_execution(job, rows):
    suite = job['suite']
    for index, (t, control) in enumerate(zip(rows, controls(suite), strict=True)):
        validate_job_trace(job, t, index)
        require(control == (index, t['original_input_visual_tokens'], t['input_text_tokens']),
                'Input geometry differs from Static 004')


def review(*, followup=False):
    for path, checksum in RECEIPTS.items():
        require(audit.sha(path / 'manifest.json') == checksum, 'Changed ' + path.name)
        audit.verify(path)
    protocol, previous = [read(p / 'protocol.json') for p in (SMOKE, STATIC)]
    gate, feature = [read(SMOKE / name) for name in ('gate.json', 'feature_reduction_gate.json')]
    policy = protocol['policy']
    require(gate['status'] == feature['status'] == 'passed' and
            all(gate['checks'][k]['status'] == 'passed' for k in ('adapter','arithmetic','dynamic_fastv'))
            and gate['model_identity'] == previous['model_identity']
            and gate['environment'] == feature['environment'] == read(STATIC / 'parent_gate.json')['environment']
            and feature['w8_gate_sha256'] == policy['w8_gate_sha256']
            and read(SMOKE / 'datasets/image_assets.json') == read(STATIC / 'datasets/image_assets.json'),
            'Smoke gate or control identity mismatch')
    code = sources(followup=followup)
    for record in [protocol['code'], gate['source_identity'], feature['source_identity']]:
        require(all(code[k] == v for k, v in record.items()), 'Reviewed sources changed')
    # This runner gained feature dispatch after static 004. Its baseline/static branches were reviewed.
    for k, v in previous['source_identity'].items():
        if k in code and k != 'evaluation/runners/run_token_reduction_matrix.py':
            require(code[k] == v, 'Static control source drift: ' + k)
    for key in ('seed','image_min_pixels','image_max_pixels','max_new_tokens','profile_samples',
                'profile_tokens','profile_repeats','profile_warmup','fastv_score_layer','attention',
                'w8_runtime','w8_precision_policy','w8_gate_contract'):
        require(policy[key] == previous['policy'][key], 'Static control policy drift: ' + key)
    for check in feature['checks']:
        require(check['status'] == 'passed' and check['repeat_exact'] and check['fused_w8_calls'] > 0,
                'Feature gate incomplete')
        if check['config']['method'] == 'sparsevlm':
            require(any(e['recycled_source_tokens'] > e['recycled_clusters'] > 0
                        for e in check['telemetry']['selection_events']), 'Missing recycling coverage')
    require(read(EXP / 'feature_reduction.json') == policy['feature_reduction'], 'Changed reducer settings')
    for suite in IMAGE_SUITES:
        population = previous['policy']['image_pilot']['suites'][suite]
        for method in ('baseline', 'fastv'):
            done = read(STATIC / cell(suite, method) / 'completion.json')
            require(done['count'] == COUNTS[suite] and done['sample_identity'] == population['sample_identity'],
                    'Unmatched static population')
    matched, first = set(), []
    for method in ('baseline', 'fastv', *METHODS):
        folder = SMOKE / cell('mmstar', method)
        done = read(folder / 'completion.json')
        matched.add(done['sample_identity'])
        require(done['count'] == 3 and done['output_cutoffs'] == done['scoring']['errors'] == 0,
                'Incomplete smoke')
        rows = [json.loads(line) for f in sorted(folder.glob('telemetry-*.jsonl')) for line in f.read_text().splitlines()]
        require(len(rows) == 3, 'Smoke coverage')
        for i, t in enumerate(rows):
            validate_trace(method, t, i)
            if method == 'fastv':
                first.append(t['retained_original_visual_ids'])
            if method == 'dynamic_fastv':
                require(t['retained_original_visual_ids_by_step'][0] == first[i], 'First-step disagreement')
        print(method, 'mean model ms', round(sum(r['model_seconds'] for r in rows)*1000/3, 2))
    require(len(matched) == 1, 'Smoke populations differ')
    return protocol, previous, code


def prior(frozen, suite, method):
    return frozen.get('recovery', {}).get('cells', {}).get(str(cell(suite, method)))


def completion(root, frozen, suite, method, tracker=None):
    prefix = cell(suite, method, frozen)
    if not (root / prefix / 'COMPLETE.json').is_file():
        return None
    evidence = tracker or audit.Evidence(root)
    done = evidence.read(prefix / 'COMPLETE.json')
    attempt = prefix / audit.component(done['attempt'])
    required = {'job.json','validated.json','runtime.json','exit.json','telemetry.jsonl','results.json','private.jsonl'}
    require(required <= done['sha256'].keys(), 'Missing completion artifacts')
    for name, checksum in done['sha256'].items():
        evidence.check(attempt / audit.component(name), checksum)
    job = evidence.read(attempt / 'job.json')
    video = suite in frozen.get('videos',{})
    if video:
        population = read(STATIC / cell(suite,'baseline') / 'completion.json')
        if frozen.get('videommmu_50'):
            from evaluation.protocols.postquant_videos import REDRAW
            if suite in REDRAW:
                # lmms hashes the ordered documents and targets, including local ordinals.
                probe = frozen['video_preflight'][suite]
                require(probe['requests'] == len(frozen['videos'][suite]['selected']) == 50,
                        'Wrong screening preflight count')
                population = dict(population, count=50, sample_identity=probe['sample_identity'])
        require({'samples.jsonl','scoring_numeric.jsonl','dataset.json'} <= done['sha256'].keys()
                and job['video_manifest'] == frozen['videos'][suite]
                and job['video_prompt_hashes'] == frozen['video_prompt_hashes'][suite]
                and done['metric'] == population['metric']
                and done['population_estimates']['subset_identity'] == frozen['videos'][suite]['subset_identity'],
                'Wrong video population or missing scoring records')
    else:
        population = frozen['policy']['image_pilot']['suites'][suite]
    runtime = evidence.read(attempt / 'runtime.json')
    check_arm(job, frozen)
    if job['model'] == 'released_bf16':
        require(runtime == dict(runtime='BF16', converted_modules=0, fused_calls=0),
                'Expected unquantized BF16 execution')
    else:
        require(runtime['converted_modules'] == 196 and runtime['exact_export_reconstruction'] is True
                and runtime['sidecar_sha256'] == frozen['model_identity']['qat_quantized_weights.bin'],
                'Packed runtime mismatch')
    require(job.get('prior') == prior(frozen, suite, method)
            and job['protocol_identity'] == digest(frozen) and job['policy'] == frozen['policy']
            and (job['suite'], job['method']) == (suite, method)
            and done['count'] == population['count'] and done['sample_identity'] == population['sample_identity']
            and (video or done['scoring']['errors'] == 0) and 0 <= done['score_percent'] <= 100
            and evidence.read(attempt / 'exit.json')['returncode'] == 0
            and evidence.read(attempt / 'validated.json') == {
                k: v for k, v in done.items() if k not in ('attempt','sha256')},
            'Invalid completion: ' + str(prefix))
    return done


def cells(frozen):
    if frozen.get('video_only'):
        from evaluation.protocols.postquant_videos import COUNTS as video_counts
        require('retention' in frozen and set(frozen.get('videos', {})) == set(video_counts),
                'Video-only follow-up requires all five matched subsets')
        # Start long suites first. Each BF16 reference must precede its reducers for export.
        suites = ('videommmu_comprehension', 'videommmu_perception', 'videommmu_adaptation',
                  'videomme', 'tempcompass')
        require(set(suites) == set(video_counts), 'Unexpected video schedule')
        return ([(s, m) for s in suites for m in FOLLOWUP if m != 'dynamic_fastv']
                + [(s, 'dynamic_fastv') for s in suites])
    if 'retention' in frozen:
        return [(s,m) for s in [*COUNTS, *sorted(frozen.get('videos',{}))] for m in FOLLOWUP]
    return CELLS + [(s,m) for s in sorted(frozen.get('videos',{})) for m in METHODS]


def pending(root, frozen, retry_failed=False):
    queue = []
    for suite, method in cells(frozen):
        source = prior(frozen, suite, method)
        if source and source['complete']:
            require(not (root / cell(suite, method)).exists(), 'Duplicate recovered cell')
            continue
        if completion(root, frozen, suite, method) is not None:
            continue
        folder = root / cell(suite, method, frozen)
        attempts = sorted(folder.glob('attempt_*'))
        if attempts and not retry_failed:
            status = attempts[-1] / 'exit.json'
            if status.exists():
                result = read(status)
                require(result.get('interrupted') or result['returncode'] == 0,
                        f'Review failed job before explicit --retry-failed: {status}')
        queue.append((suite, method))
    return queue
