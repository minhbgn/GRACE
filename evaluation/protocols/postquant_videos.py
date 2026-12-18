"""Static 004 video populations, joint protocol and fail-closed numerical checks."""
import gzip
import json
import math

from evaluation.protocols import postquant_images as p
from evaluation.protocols.postquant_images import require, read, digest
from evaluation.protocols.video_fastv_contract import unpack_indices, require_environment

COUNTS = dict(tempcompass=600, videomme=100, videommmu_perception=270,
              videommmu_comprehension=285, videommmu_adaptation=50)
CONTRACT = 'postquant_joint_v1'
LIMIT = 36 * 1024**3
SCREEN = 'videommmu_50_nested_v1'
REDRAW = ('videommmu_perception', 'videommmu_comprehension')


def screening_sample(parent):
    """Subsample Static 004 within its QA-type × visual workload strata."""
    from evaluation.protocols.video_representative import allocation
    sizes = {s['stratum_identity']: s['population_questions'] for s in parent['strata']}
    require(len(sizes) == 10 and sum(sizes.values()) == parent['population_count'] == 300
            and digest(parent['selected']) == parent['subset_identity'], 'Unexpected sampling frame')
    quotas = allocation(sizes, 50)
    selected, strata = [], []
    for group in parent['strata']:
        key = group['stratum_identity']
        pool = [item for item in parent['selected'] if item['stratum_identity'] == key]
        n, total = quotas[key], sizes[key]
        require(n <= len(pool) == group['selected_questions'], 'Insufficient stratum coverage')
        strata.append(dict(group, selected_questions=n, parent_questions=len(pool)))
        # A separate stable ordering from the parent's random.Random(42) draw.
        pool.sort(key=lambda item: digest([SCREEN, 42, key, item['question_identity']]))
        for item in pool[:n]:
            selected.append(dict(item, inclusion_probability=n/total, expansion_weight=total/n))
    selected.sort(key=lambda item: item['index'])
    require(len({item['video_identity'] for item in selected}) == len(selected) == 50
            and math.isclose(sum(item['expansion_weight'] for item in selected), 300),
            'Invalid screening sample')
    # Old backtests, uncertainty and acceptance flags apply only to the parent.
    manifest = {k: parent[k] for k in ('population_identity', 'population_count', 'annotation_sha256', 'source_reference')}
    return dict(manifest, design=SCREEN, seed=42, parent_subset_identity=parent['subset_identity'],
                selected=selected, strata=strata, subset_identity=digest(selected), selected_video_count=50,
                quality_equivalence_validated=False, fresh_w8_timing_validated=False)


def screen(previous):
    videos = previous['videos'].copy()
    prompts = previous['video_prompt_hashes'].copy()
    for suite in REDRAW:
        parent = videos[suite]
        by_index = {item['index']: value for item, value in zip(parent['selected'], prompts[suite], strict=True)}
        videos[suite] = screening_sample(parent)
        prompts[suite] = [by_index[item['index']] for item in videos[suite]['selected']]
    return dict(videos=videos, video_prompt_hashes=prompts, videommmu_50=True)


def job_controls(job):
    """Keep historical geometry and sampling checks, with new ordinals and weights."""
    suite, manifest = job['suite'], job['video_manifest']
    if manifest.get('design') != SCREEN:
        yield from controls(suite)
        return
    parent = read(p.STATIC/'protocol.json')['videos'][suite]
    require(suite in REDRAW and manifest == screening_sample(parent), 'Screening manifest drift')
    by_index = {r['source_index']: r for r in controls(suite)}
    for i, item in enumerate(manifest['selected']):
        row = by_index[item['index']]
        require(row['question_identity'] == item['question_identity'], 'Screening control drift')
        yield dict(row, index=i, expansion_weight=item['expansion_weight'])


def sources():
    files = ['protocols/' + name for name in ('video_fastv_runtime','video_fastv_contract',
        'video_memory_runtime','postquant_video_worker','postquant_videos','video_reducers')]
    files += ['workers/postquant_videos', 'tests/video_fastv_checks','tests/check_video_reducers',
              'tests/check_fastv_w8','tests/check_video_fastv_w8']
    return {'evaluation/'+f+'.py':p.audit.sha(p.ROOT / ('evaluation/'+f+'.py')) for f in files}


def controls(suite, method='baseline'):
    for path in sorted((p.STATIC / p.cell(suite,method)).glob('telemetry-*.jsonl.gz')):
        with gzip.open(path, 'rt') as stream:
            for line in stream:
                t = json.loads(line)
                yield {k:t[k] for k in ('index','question_identity','source_index','expansion_weight',
                    'baseline_sampling_identity','original_input_visual_tokens','input_text_tokens')} | {
                        'groups':t['video_adaptation']['temporal_groups']}


def sampling(meta):
    return digest(dict(meta, adaptation={k:v for k,v in meta['adaptation'].items()
                                        if k not in ('requested_method','requested_retention')}))


def review(previous):
    require(set(previous['videos']) == set(COUNTS) and previous['policy']['video_fps'] == 2,
            'Video scope changed')
    for name,value in sources().items():
        if name in previous['source_identity'] and not name.endswith(('postquant_video_worker.py','video_fastv_checks.py')):
            require(value == previous['source_identity'][name], 'Static video dependency changed: '+name)
    for suite,count in COUNTS.items():
        manifest = previous['videos'][suite]
        require(len(manifest['selected']) == len(previous['video_prompt_hashes'][suite]) == count
                and digest(manifest['selected']) == manifest['subset_identity'], 'Video subset changed')
        a,b = [read(p.STATIC / p.cell(suite,m) / 'completion.json') for m in ('baseline','fastv')]
        require(a['sample_identity'] == b['sample_identity'] and a['count'] == b['count'] == count
                and all(x['population_estimates']['subset_identity'] == manifest['subset_identity']
                        for x in (a,b)), 'Unpaired Static 004 videos')
        for i,(x,y,item) in enumerate(zip(controls(suite),controls(suite,'fastv'),manifest['selected'],strict=True)):
            require(x == y and x['index'] == i and x['source_index'] == item['index']
                    and x['question_identity'] == item['question_identity']
                    and x['expansion_weight'] == item['expansion_weight'], 'Video control geometry drift')


def prepare(frozen, previous):
    from evaluation.protocols import postquant_video_worker as w
    review(previous)
    w.configure_tasks().source_check()
    sample = screen(previous) if frozen.get('videommmu_50') else previous
    frozen.update(kind=CONTRACT,videos=sample['videos'],video_prompt_hashes=sample['video_prompt_hashes'],
                  video_code=sources(),video_preflight={})
    frozen['policy']['video_fps'] = 2
    for suite in COUNTS:
        rows,_ = w.resolved_rows(suite,frozen['videos'][suite])
        rendered,docs = w.rendered_rows(suite,rows,frozen['policy'])
        prompts = frozen['video_prompt_hashes'][suite]
        require([digest(row['prompt']) for row in rendered] == prompts, 'Video prompt drift: '+suite)
        frozen['video_preflight'][suite] = w.preflight_harness(suite,docs,prompts,frozen['policy'])


def binding(frozen):
    return digest({k:v for k,v in frozen.items() if k != 'video_gate_sha256'})


VISION_CONTRACT = 'qwen3vl_native_group_and_clip_v2'
VISION_CHECKS = ('grouped_bf16','whole_bf16','cross_shape_fp32','cross_shape_bf16',
                 'bf16_reduced_reduction_disabled')


def validate_vision(report, *, grid=(7,18,36), width=2048, text=100):
    """Require both native BF16 controls and the independent full-precision check."""
    require(report.get('contract') == VISION_CONTRACT and report.get('grid') == list(grid)
            and report.get('structure_exact') is True, 'Video feature identity or layout mismatch')
    n = math.prod(grid)//4
    for name in VISION_CHECKS:
        rows = report.get(name,[])
        require(len(rows) == 4, 'Expected pooled and three DeepStack tensors for '+name)
        dtype = 'torch.float32' if name == 'cross_shape_fp32' else 'torch.bfloat16'
        tolerance = 0. if name in ('grouped_bf16','whole_bf16') else .01
        for i,r in enumerate(rows):
            shape = [1,n+text,width] if name == 'cross_shape_bf16' and i == 0 else [n,width]
            require(r.get('actual_shape') == r.get('expected_shape') == shape
                    and r.get('actual_dtype') == r.get('expected_dtype') == dtype
                    and r.get('finite') is True and r['elements'] == math.prod(shape)
                    and r['atol'] == r['rtol'] == tolerance and 0 <= r['max_abs'] < math.inf
                    and 0 <= r['mismatched_elements'] <= r['elements']
                    and r['passed'] is (r['mismatched_elements'] == 0),
                    f'Incomplete vision evidence for {name} tensor {i}')
            if name in ('grouped_bf16','whole_bf16','cross_shape_fp32'):
                require(r['passed'] and (tolerance > 0 or r['max_abs'] == 0),
                        f'Vision mismatch for {name} tensor {i}, max abs {r["max_abs"]}')
    stages = report.get('stages',[])
    names = ['patch_embed', *[f'block_{i}' for i in range(len(stages)-2)], 'merger']
    require(len(stages) >= 3 and [s['name'] for s in stages] == names and
            all(0 <= s['max_abs'] < math.inf and (s['different'] == 0) == (s['max_abs'] == 0)
                for s in stages), 'Incomplete native vision diagnostics')
    require(stages[-1]['max_abs'] == report['cross_shape_bf16'][0]['max_abs'],
            'Native merger does not explain the streamed embedding difference')


def validate_gate(frozen, gate):
    ratio = frozen.get('retention', .5)
    if 'retention' in frozen:
        validate_image_gate(frozen, gate)
        if 'videos' not in frozen:
            return
    require(gate['status'] == 'passed' and gate['binding'] == binding(frozen)
            and gate['baseline_sampling_identity'] == next(controls('tempcompass'))['baseline_sampling_identity']
            and set(gate['adapter_checks']) == set(p.METHODS), 'Video gate binding or coverage mismatch')
    if 'recovery' in frozen or 'retention' in frozen:
        require(gate.get('priority_storage_checked') is True, 'Missing direct-write priority gate')
    validate_vision(gate.get('vision',{}))
    original = read(p.SMOKE/'gate.json')
    require(gate['vision']['precision_settings'] == original['precision_settings'],
            'Video vision precision differs from W8 gate')
    require_environment(gate['environment'], original['environment'])
    for m,r in gate['adapter_checks'].items():
        checks = r['checks']
        require(r['fused_w8_calls'] > 0 and 0 < r['peak_gpu_allocated_bytes'] <= LIMIT
                and checks[0]['native_steps'] == 3 and [c['retention'] for c in checks] == [1.,ratio]
                and [c['selection_calls'] for c in checks] == [0,3 if m in ('dynamic_fastv','sparsevlm') else 1]
                and all(c['greedy_exact'] and c['repeat_exact'] and c['reference_steps'] == 3
                        and math.isfinite(c['max_abs_error']) for c in checks), 'Incomplete video gate')
        validate_generation(m,r['trace'],1134,100,3,7,retention=ratio)
        if m == 'sparsevlm':
            require(any(e['recycled_source_tokens'] > e['recycled_clusters'] > 0
                        for e in r['trace']['selection_events']), 'Missing merged clusters')


def validate_generation(method,t,n,text,steps,groups,*,kv_bytes=4096,chunk=512,retention=.5):
    require(t['method_variant'] == method and t['video_contract'] == 'global_video_reducers_v1'
            and t['prefill_chunk_tokens'] == chunk and 0 < steps <= 256 and n > 0 and text > 0
            and n+text+256 <= 131072 and groups > 0 and n % groups == 0
            and t['original_input_visual_tokens'] == n, 'Invalid video decoder contract')
    target = max(1,round(n*retention))
    dynamic = method == 'dynamic_fastv'
    layers = [n]*28
    ids = unpack_indices(t['selected_visual_ids'])
    if dynamic:
        layers[2:] = [target]*26
        require(t['prefix_evaluations'] == t['selection_calls'] == steps
                and t['score_layer'] == 1 and len(t['selected_visual_ids_by_step']) == steps
                and t['recomputed_prefix_tokens'] == sum(n+text+i for i in range(1,steps)),
                'Missing prefix replay')
        prior = None
        for receipt,reentry in zip(t['selected_visual_ids_by_step'],t['reentered_visual_tokens_by_step'],strict=True):
            current = set(unpack_indices(receipt))
            require(receipt['length'] == n and len(current) == target and
                    reentry == (0 if prior is None else len(current-prior)), 'Invalid dynamic membership')
            prior = current
        require(prior == set(ids), 'Final dynamic selection mismatch')
    else:
        schedule = [1,5,14] if method == 'sparsevlm' else [1]
        events = t['selection_events']
        require(t['selection_calls'] == len(schedule) and [e['score_layer'] for e in events] == schedule
                and t['method_config']['retention'] == retention and t['method_config']['method'] == method,
                'Wrong feature schedule')
        prior = set(range(n))
        for layer,event in zip(schedule,events):
            before = len(prior)
            current = set(unpack_indices(event['selected_visual_ids']))
            links = event['recycled_groups']
            if method == 'dart':
                ni = min(4,before)
                pivots = len(event['pivot_positions'])
                quota = math.floor(before*retention/pivots)
                after = min(before,ni+pivots*quota)
                require(not links and len(event['image_pivot_positions']) == ni and
                        ni < pivots <= ni+4 and event['per_pivot_quota'] == quota and
                        sum(event['actual_quotas'])+ni == after, 'Invalid DART quota')
            else:
                rank = p.sparse_rank(event, method, before)
                size = before * len(event['rater_original_positions']) * 4
                if 'priority_bytes' in event or 'priority_preallocated' in event or size > 256 * 1024**2:
                    require(event.get('priority_bytes') == size and
                            event.get('priority_preallocated') is (size > 256 * 1024**2),
                            'SparseVLM priority storage mismatch')
                drop = before-target if method == 'sparsevlm_fixed' else min(before-1,math.floor((1-retention)*(before-rank)))
                recycle = min(drop, math.floor(drop*.3)+1) if method == 'sparsevlm' else 0
                centers = min(recycle, math.floor(recycle*.1)+1)
                after = before-drop+centers
                members = [i for c,g in links for i in g]
                require((rank is None or rank <= len(event['rater_original_positions']))
                        and event['rater_original_positions'] == events[0]['rater_original_positions']
                        and event['deleted_visual_tokens'] == drop and event['recycled_source_tokens'] == recycle
                        and event['recycled_clusters'] == len(links) == centers and len(members) == recycle
                        and len(set(members)) == recycle and set(members) <= prior
                        and set(members) & current == {c for c,g in links}
                        and all(c in g for c,g in links), 'SparseVLM rank, budget or lineage mismatch')
            require(current <= prior and event['selected_visual_ids']['length'] == n
                    and before == event['input_visual_tokens'] and after == event['output_visual_tokens']
                    == len(current), 'Invalid global selection')
            layers[layer+1:] = [after]*(27-layer)
            prior = current
        require(prior == set(ids), 'Final anchors mismatch')
    positions = t['selected_positions']
    extra = steps-1 if dynamic else 0
    temporal = [0]*groups
    for i in ids:
        temporal[i//(n//groups)] += 1
    require(t['retained_visual_tokens_by_temporal_group'] == temporal and t['selected_visual_ids']['length'] == n
            and t['decoder_layer_visual_tokens'] == layers and len(ids) == t['input_visual_tokens'] == layers[-1]
            and positions['length'] == n+text+extra and len(unpack_indices(positions)) == len(ids)+text+extra,
            'Invalid anchor coverage')
    physical = [[v+text+i for v in layers] for i in range(steps)]
    history = [[0]*28]*steps if dynamic else physical
    replay = sum(map(sum,physical[1:])) if dynamic else 0
    require((not dynamic or t['temporary_kv_tokens_by_step'] == physical)
            and t['cache_lengths_by_step'] == history and t['final_kv_tokens_by_layer'] == history[-1]
            and t['final_kv_bytes_by_layer'] == [v*kv_bytes for v in history[-1]]
            and t['final_kv_bytes'] == sum(history[-1])*kv_bytes and t['final_kv_tokens'] == history[-1][-1]
            and t['decoder_token_layer_workload'] == sum(physical[0]) + (replay if dynamic else 28*(steps-1))
            and t['decode_recompute_token_layer_workload'] == replay, 'Invalid video KV or decoder work')


def validate_job_trace(job, t, control):
    validate_trace(job['method'], t, control, retention=job['retention'])


def validate_trace(method,t,control,*,retention=.5):
    require(all(t[k] == v for k,v in control.items() if k != 'groups') and t['max_new_tokens'] == 256
            and t['fused_int4_calls'] == 0 and t['fixed_output_profile_tokens'] == 32, 'Video control mismatch')
    profiles = t['fixed_output_profile_records']
    require(len(profiles) == (4 if t['index'] < 3 else 0)
            and [r['model_seconds'] for r in profiles[1:]] == t['fixed_output_profile_seconds'],
            'Video profiling coverage mismatch')
    for r in [t,*profiles]:
        dense = method == 'baseline'
        require(0 < r['peak_gpu_allocated_bytes'] <= LIMIT
                and (r['fused_w8_calls'] == 0 if dense else r['fused_w8_calls'] > 0)
                and 0 < r['model_seconds'] < math.inf and (dense or 0 <= r['selector_seconds'] < math.inf)
                and r['video_adaptation']['temporal_groups'] == control['groups']
                and r['video_adaptation']['requested_retention'] == retention
                and (r is t or r['output_text_tokens'] == 32), 'Video memory, profiling or packing failure')
        n, text = control['original_input_visual_tokens'], control['input_text_tokens']
        if method in ('baseline','fastv'):
            validate_static(method, r, n, text, r['output_text_tokens'], control['groups'], retention)
        else:
            validate_generation(method,r,n,text,r['output_text_tokens'],control['groups'],retention=retention)


def validate_static(method, t, n, text, steps, groups, retention, *, kv_bytes=4096):
    from evaluation.protocols.video_fastv_contract import VIDEO_CONTRACT
    dense = method == 'baseline'
    keep = n if dense else max(1, round(n * retention))
    layers = [n]*2 + [keep]*26
    final = [text + v + steps - 1 for v in layers]
    require(0 < steps <= 256 and n + text + 256 <= 131072 and n % groups == 0
            and t['original_input_visual_tokens'] == n and t['input_text_tokens'] == text
            and t['input_visual_tokens'] == keep and t['decoder_layer_visual_tokens'] == layers
            and t['final_kv_tokens_by_layer'] == final and t['final_kv_tokens'] == final[-1]
            and t['final_kv_bytes_by_layer'] == [v * kv_bytes for v in final]
            and t['final_kv_bytes'] == sum(final) * kv_bytes, 'Static video geometry or cache mismatch')
    if dense:
        require(retention == 1., 'BF16 must retain the entire input')
        return
    ids = unpack_indices(t['selected_visual_ids'])
    temporal = [0] * groups
    for i in ids:
        temporal[i // (n // groups)] += 1
    require(t['video_contract'] == VIDEO_CONTRACT and t['score_layer'] == t['selection_calls'] == 1
            and len(ids) == keep and t['selected_visual_ids']['length'] == n
            and t['selected_positions']['length'] == n+text
            and len(unpack_indices(t['selected_positions'])) == keep+text
            and t['retained_visual_tokens_by_temporal_group'] == temporal
            and t['cache_lengths_by_step'] == [[v + text + i for v in layers] for i in range(steps)],
            'Static FastV video selection mismatch')


def validate_optimized_prefill(checks):
    require(set(checks) == set(p.FOLLOWUP[1:]), 'Missing optimized image comparison')
    for method, result in checks.items():
        for key in ('reference_seconds', 'optimized_seconds'):
            require(len(result.get(key, [])) == 4 and all(0 < t < math.inf for t in result[key]),
                    'Missing optimized image timings for ' + method)
        require(result['steps'] == 4 and result['fused_w8_calls'] > 0
                and result['logits_exact'] is True and result['tokens_exact'] is True
                and result['trace_exact'] is True and result['retained_visual_tokens'] > 0,
                'Failed optimized image comparison for ' + method)


def validate_image_gate(frozen, gate):
    from evaluation.protocols.feature_reduction_contract import validate_gate as validate_features
    ratio = frozen['retention']
    policy = frozen['policy']
    require(gate['binding'] == binding(frozen) and gate['status'] == 'passed'
            and gate['retention'] == ratio and gate['bf16'] == dict(runtime='BF16', fused_calls=0,
            converted_modules=0, image_steps=3, video_steps=3 if 'videos' in frozen else 0)
            and gate['images']['image_sha256'] == frozen['fixture_sha256'], 'Follow-up gate mismatch')
    require_environment(gate['environment'], read(p.SMOKE/'gate.json')['environment'])
    validate_features(gate['images'], methods=p.METHODS[1:], ratios=[ratio],
                      options=policy['feature_reduction'], w8_gate_hash=policy['w8_gate_sha256'],
                      attention='sdpa', runtime='packed', allow_fp16=False)
    require(policy.get('optimized_prefill') is True, 'Missing follow-up image runtime')
    validate_optimized_prefill(gate['images'].get('optimized_prefill', {}))
    fastv = gate['fastv']
    require(fastv['fused_w8_calls'] > 0 and fastv['repeat_exact'] and fastv['same_first_selection']
            and fastv['replay_steps'] == 4 and fastv['kept'] == max(1,round(fastv['original']*ratio)),
            'Missing FastV image checks')
    if 'videos' in frozen:
        static = gate['static_video']
        require(static['fused_w8_calls'] > 0 and static['reference_steps'] == 3 and static['repeat_exact']
                and static['trace']['selected_visual_ids'] ==
                    gate['adapter_checks']['dynamic_fastv']['trace']['selected_visual_ids_by_step'][0],
                'Missing static FastV gate or first-step mismatch')
        validate_static('fastv',static['trace'],1134,100,3,7,ratio)
