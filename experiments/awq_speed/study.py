"""Offline protocol and paired analyses. Never infer kernel speeds from different weights."""
from pathlib import Path
from statistics import median

from evaluation.protocols import postquant_images as p, video_trial as t
from evaluation.protocols.postquant_images import require
from experiments.packed_w8_speed import initialize, study as old
from experiments.packed_w8_speed.backend import SHAPES, key
from experiments.video_inference_optimization import adaptive as a
from experiments.video_inference_optimization.adaptive_audit import identity, positive, numeric

HERE = Path(__file__).resolve().parent
LOCAL = p.ROOT/'experiments/qat_int4_token_reduction_576_seed42/experiment.json'
REPO = 'ForeverBlue/Qwen3-VL-2B-GRACE-W4G128-AWQ'
REV = '2a4cde13a84962f0fe17861057a86746652524e0'
BLOCKS = [[a.key('tempcompass', i) for i in a.QUEUES['tempcompass']], ['videomme-14']]
CASES = sum(BLOCKS, [])
ROWS = [1, old.prompt('videomme-14') % 512, 512]
ERROR_LIMIT = .02
ARMS = ['bf16', 'local_triton', 'release_triton', 'release_cuda']
MODES = ['natural', 'fixed32']


def sources():
    paths = [HERE/f'{name}.py' for name in ('__init__', 'run', 'study', 'worker', 'evidence')]
    paths.extend([LOCAL, p.ROOT/'evaluation/protocols/int4_gemm.py',
                  p.ROOT/'evaluation/protocols/token_reduction_runtime.py',
                  p.ROOT/'qwen-vl-finetune/scripts/deploy_awq_qwen.py',
                  p.ROOT/'qwen-vl-finetune/scripts/constrained_experiment.py'])
    paths.extend(p.ROOT/f'qwen-vl-finetune/qwenvl/quantize/{name}.py'
                 for name in ('__init__', 'awq_linear', 'qat_to_awq'))
    return old.sources() | {str(path.relative_to(p.ROOT)): p.audit.sha(path) for path in paths}


def plan(backend):
    require(backend in ('fused', 'triton'), 'Unknown backend')
    init = initialize.plan()
    require(init['matches_exp022_selection'] and init['video_pipeline']['preset'] == 'B+C2+D'
            and init['model_identities'] == a.frozen_ids(), 'EXP-022 controls drift')
    arms = ARMS if backend == 'fused' else ARMS[:-1]
    return dict(contract='grace_awq_w4_video_v1', sources=sources(), backend=backend,
                controls=init['video_controls'], pipeline=init['video_pipeline'],
                identities=a.frozen_ids(), exp022=init['exp022_manifest_sha256'],
                local=p.read(LOCAL)['models']['qat_w4'], release=dict(repo=REPO, revision=REV),
                blocks=BLOCKS, modes=MODES, rounds=[arms, arms[::-1]], shape_rows=ROWS,
                w4=dict(group=128, scales='fp16', activations='fp16', zero=8, modules=196),
                max_relative_l2=ERROR_LIMIT, target=1.02, retention=1., scoring=False, minutes_cap=90)


def calls(arm, name, steps):
    return 0 if arm == 'bf16' else 196*((old.prompt(name)+511)//512 + steps-1)


def micro_summary(rows):
    require(len(rows) == len(SHAPES)*len(ROWS), 'Incomplete projection measurements')
    costs = {}
    for (shape, m), row in zip(((s, m) for s in SHAPES for m in ROWS), rows, strict=True):
        require(set(row) == {'shape', 'm', 'relative_l2', 'ms'} and row['shape'] == key(shape)
                and row['m'] == m and numeric([row['relative_l2']]) and row['relative_l2'] <= ERROR_LIMIT
                and len(row['ms']) == 7 and all(map(positive, row['ms'])), 'Arithmetic or timing drift')
        costs[str(m)] = costs.get(str(m), 0.) + median(row['ms'])*SHAPES[shape]
    return costs


def summarize(data, arm, limit):
    require(set(data) == {'packed', 'micro', 'inputs', *MODES}
            and (identity(data['packed']) if arm != 'bf16' else data['packed'] is None)
            and set(data['inputs']) == set(CASES) and all(map(identity, data['inputs'].values())),
            'Invalid weight or input receipts')
    if arm == 'bf16':
        require(data['micro'] == [], 'Unexpected BF16 diagnostics')
    result = dict(micro=micro_summary(data['micro']) if arm != 'bf16' else {})
    for mode in MODES:
        blocks = data[mode]
        require(len(blocks) == len(BLOCKS), 'Missing suite')
        rows = []
        for cases, block in zip(BLOCKS, blocks, strict=True):
            require(set(block) == {'seconds', 'rows'} and positive(block['seconds'])
                    and [r['case'] for r in block['rows']] == cases, 'Suite drift')
            for name, r in zip(cases, block['rows'], strict=True):
                steps = r['tokens']
                require(set(r) == {'case', 'tokens', 'calls', 'trace', 'kv', 'peak', 'reserved',
                                   'vision', 'prefill', 'decode', 'model', 'wait', 'cpu'}
                        and type(steps) is int and 1 <= steps <= 256 and (mode == 'natural' or steps == 32)
                        and r['calls'] == calls(arm, name, steps) and identity(r['trace'])
                        and r['kv'] == (old.prompt(name)+steps-1)*28*4096
                        and 0 < r['peak'] <= limit and r['peak'] <= r['reserved']
                        and numeric([r['decode'], r['wait']])
                        and all(positive(r[k]) for k in ('model', 'vision', 'prefill', 'cpu'))
                        and r['vision']+r['prefill']+r['decode'] <= r['model']+.001,
                        'Invalid execution metrics')
                rows.append(r)
            require(sum(r['model'] for r in block['rows']) <= block['seconds'], 'Window timing drift')
        elapsed = sum(b['seconds'] for b in blocks)
        result[mode] = dict(seconds=elapsed, requests_s=len(rows)/elapsed, lengths=[r['tokens'] for r in rows],
                            peak_gib=max(r['peak'] for r in rows)/t.GIB,
                            **{k: sum(r[k] for r in rows) for k in ('vision', 'prefill', 'decode', 'model')})
    return result


def compare(rounds, arm, control='bf16'):
    pairs = []
    for group in rounds:
        x, y = group[arm], group[control]
        pairs.append(dict(natural=y['natural']['seconds']/x['natural']['seconds'],
                          fixed32=y['fixed32']['seconds']/x['fixed32']['seconds'],
                          same_lengths=x['natural']['lengths'] == y['natural']['lengths'],
                          saved_gib=y['natural']['peak_gib']-x['natural']['peak_gib']))
    ratios = [r[k] for r in pairs for k in MODES]
    verdict = 'inconclusive'
    if all(r['same_lengths'] for r in pairs):
        if max(ratios) < 1:
            verdict = 'slower'
        elif min(ratios) >= 1:
            verdict = 'at_least_parity'
    return dict(pairs=pairs, verdict=verdict, target=all(
        r['same_lengths'] and r['natural'] >= 1.02 and r['saved_gib'] > 0 for r in pairs))


def replay(plan, records, limit, incomplete):
    expected = [(i, arm) for i, arms in enumerate(plan['rounds']) for arm in arms]
    require(len(records) <= len(expected), 'Surplus stages')
    rounds = [{}, {}]
    traces = [{}, {}]
    weights, inputs = {}, None
    for (i, arm), record in zip(expected, records):
        require(set(record) == {'stage', 'elapsed', 'data'} and record['stage'] == f'{i+1}-{arm}'
                and positive(record['elapsed']), 'Order drift')
        data = record['data']
        rounds[i][arm] = summarize(data, arm, limit)
        traces[i][arm] = [r['trace'] for mode in MODES for block in data[mode] for r in block['rows']]
        if inputs is None:
            inputs = data['inputs']
        require(inputs == data['inputs'] and weights.setdefault(arm.split('_')[0], data['packed'])
                == data['packed'], 'Input or packed weights changed')
    if incomplete:
        return None
    require(len(expected) == len(records), 'Incomplete orders')
    comparisons = {arm: compare(rounds, arm) for arm in plan['rounds'][0][1:]}
    repeated = {arm: traces[0][arm] == traces[1][arm] for arm in plan['rounds'][0]}
    matched = []
    action = 'fused_unmeasured'
    if plan['backend'] == 'fused':
        comparisons['cuda_vs_triton'] = compare(rounds, 'release_cuda', 'release_triton')
        matched = [sum(x == y for x, y in zip(d['release_cuda'], d['release_triton'], strict=True))
                   for d in traces]
        action = {'slower': 'continue_EXP025', 'at_least_parity': 'review_W4_runtime',
                  'inconclusive': 'inconclusive'}[comparisons['release_cuda']['verdict']]
        if not all(repeated.values()):
            action = 'inconclusive'
    return dict(rounds=rounds, comparisons=comparisons, action=action, repeatable=repeated,
                same_weight_trace_matches=matched)
