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
    frozen.update(kind=CONTRACT,videos=previous['videos'],video_prompt_hashes=previous['video_prompt_hashes'],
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


def validate_gate(frozen, gate):
    require(gate['status'] == 'passed' and gate['binding'] == binding(frozen)
            and gate['baseline_sampling_identity'] == next(controls('tempcompass'))['baseline_sampling_identity']
            and gate['native_features_match'] and set(gate['adapter_checks']) == set(p.METHODS), 'Video gate binding or coverage mismatch')
    require_environment(gate['environment'], read(p.SMOKE/'gate.json')['environment'])
    for m,r in gate['adapter_checks'].items():
        checks = r['checks']
        require(r['fused_w8_calls'] > 0 and 0 < r['peak_gpu_allocated_bytes'] <= LIMIT
                and checks[0]['native_steps'] == 3 and [c['retention'] for c in checks] == [1.,.5]
                and [c['selection_calls'] for c in checks] == [0,3 if m in ('dynamic_fastv','sparsevlm') else 1]
                and all(c['greedy_exact'] and c['repeat_exact'] and c['reference_steps'] == 3
                        and math.isfinite(c['max_abs_error']) for c in checks), 'Incomplete video gate')
        validate_generation(m,r['trace'],1134,100,3,7)
        if m == 'sparsevlm':
            require(any(e['recycled_source_tokens'] > e['recycled_clusters'] > 0
                        for e in r['trace']['selection_events']), 'Missing merged clusters')


def validate_generation(method,t,n,text,steps,groups,*,kv_bytes=4096,chunk=512):
    require(t['method_variant'] == method and t['video_contract'] == 'global_video_reducers_v1'
            and t['prefill_chunk_tokens'] == chunk and 0 < steps <= 256 and n > 0 and text > 0
            and n+text+256 <= 131072 and groups > 0 and n % groups == 0
            and t['original_input_visual_tokens'] == n, 'Invalid video decoder contract')
    half = max(1,round(n*.5))
    dynamic = method == 'dynamic_fastv'
    layers = [n]*28
    ids = unpack_indices(t['selected_visual_ids'])
    if dynamic:
        layers[2:] = [half]*26
        require(t['prefix_evaluations'] == t['selection_calls'] == steps
                and t['score_layer'] == 1 and len(t['selected_visual_ids_by_step']) == steps
                and t['recomputed_prefix_tokens'] == sum(n+text+i for i in range(1,steps)),
                'Missing prefix replay')
        prior = None
        for receipt,reentry in zip(t['selected_visual_ids_by_step'],t['reentered_visual_tokens_by_step'],strict=True):
            current = set(unpack_indices(receipt))
            require(receipt['length'] == n and len(current) == half and
                    reentry == (0 if prior is None else len(current-prior)), 'Invalid dynamic membership')
            prior = current
        require(prior == set(ids), 'Final dynamic selection mismatch')
    else:
        schedule = [1,5,14] if method == 'sparsevlm' else [1]
        events = t['selection_events']
        require(t['selection_calls'] == len(schedule) and [e['score_layer'] for e in events] == schedule
                and t['method_config']['retention'] == .5 and t['method_config']['method'] == method,
                'Wrong feature schedule')
        prior = set(range(n))
        for layer,event in zip(schedule,events):
            before = len(prior)
            current = set(unpack_indices(event['selected_visual_ids']))
            links = event['recycled_groups']
            if method == 'dart':
                ni = min(4,before)
                pivots = len(event['pivot_positions'])
                quota = math.floor(before*.5/pivots)
                after = min(before,ni+pivots*quota)
                require(not links and len(event['image_pivot_positions']) == ni and
                        ni < pivots <= ni+4 and event['per_pivot_quota'] == quota and
                        sum(event['actual_quotas'])+ni == after, 'Invalid DART quota')
            else:
                rank = event['priority_rank']
                drop = before-half if method == 'sparsevlm_fixed' else (before-rank)//2
                recycle = min(drop, math.floor(drop*.3)+1) if method == 'sparsevlm' else 0
                centers = min(recycle, math.floor(recycle*.1)+1)
                after = before-drop+centers
                members = [i for c,g in links for i in g]
                require(0 <= rank <= min(before,len(event['rater_original_positions']))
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


def validate_trace(method,t,control):
    require(all(t[k] == v for k,v in control.items() if k != 'groups') and t['max_new_tokens'] == 256
            and t['fused_int4_calls'] == 0 and t['fixed_output_profile_tokens'] == 32, 'Video control mismatch')
    profiles = t['fixed_output_profile_records']
    require(len(profiles) == (4 if t['index'] < 3 else 0)
            and [r['model_seconds'] for r in profiles[1:]] == t['fixed_output_profile_seconds'],
            'Video profiling coverage mismatch')
    for r in [t,*profiles]:
        require(0 < r['peak_gpu_allocated_bytes'] <= LIMIT and r['fused_w8_calls'] > 0
                and 0 < r['model_seconds'] < math.inf and 0 <= r['selector_seconds'] < math.inf
                and r['video_adaptation']['temporal_groups'] == control['groups']
                and (r is t or r['output_text_tokens'] == 32), 'Video memory, profiling or packing failure')
        validate_generation(method,r,control['original_input_visual_tokens'],control['input_text_tokens'],
                            r['output_text_tokens'],control['groups'])
