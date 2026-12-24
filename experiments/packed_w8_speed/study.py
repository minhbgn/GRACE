"""Frozen unscored study and deterministic decisions shared by the worker and replay."""
from pathlib import Path
from statistics import median

from evaluation.protocols import postquant_images as p, video_trial as t
from evaluation.protocols.postquant_images import require
from evaluation.protocols.video_trial_profile import summarize
from experiments.video_inference_optimization import adaptive as a
from experiments.video_inference_optimization.adaptive_audit import positive, numeric, identity
from . import initialize
from .backend import CONFIGS, PRECISION, SHAPES, key

HERE = Path(__file__).resolve().parent
PROBES = ('tempcompass-0', 'videomme-14')
BLOCKS = ('tempcompass', 'videomme', 'long')
ARMS = ('bf16', 'packed', 'fast')
DIAGNOSTICS = ('bf16', 'dense_qat', 'packed')
MINIMUM = 1.02


def sources():
    paths = [HERE/f'{name}.py' for name in
             ('backend', 'kernel', 'initialize', 'diagnostics', 'study', 'worker', 'run', 'evidence')]
    paths.extend(p.ROOT/'evaluation/protocols'/name for name in ('video_defaults.json', 'video_pipeline.py'))
    return a.source_map() | {str(path.relative_to(p.ROOT)): p.audit.sha(path) for path in paths}


def plan():
    init = initialize.plan()
    require(init['matches_exp022_selection'] and init['video_pipeline']['preset'] == 'B+C2+D'
            and init['model_identities'] == a.frozen_ids(), 'Expected selected EXP-022 receipts')
    return dict(contract='native_w8_prefill_v1', init=init, sources=sources(), precision=PRECISION,
                configs=list(map(list, CONFIGS)), shapes={key(k): v for k, v in SHAPES.items()},
                diagnostics=list(DIAGNOSTICS), probes=list(PROBES), fixed_tokens=32,
                rounds=[list(ARMS), list(reversed(ARMS))], threshold=MINIMUM, minimum_gib_saved=1,
                fraction=.5, minutes_cap=180, quality_evaluated=False, benchmark_authorized=False)


def prompt(name):
    case = a.controls()[name]
    return case['input_text_tokens'] + case['original_input_visual_tokens']


def calls(name, steps, arm):
    full, tail = divmod(prompt(name), 512)
    return (196 * (full + bool(tail) + steps - 1) if arm in ('packed', 'fast') else 0,
            196 * full if arm == 'fast' else 0)


def profile_us(trace, index):
    ops = trace['operators']
    require(trace['chunk'] == index and any(name.startswith('aten::_scaled_dot_product') for name in ops)
            and ops['cache.update']['calls'] == 28, 'Incomplete decoder profile')
    for name, op in ops.items():
        require(name.startswith(('linear.', 'cache.update', 'mask.', 'aten::_scaled_dot_product',
                                 'aten::cat', 'aten::repeat_interleave', 'aten::copy_'))
                and op == summarize(op['rows']), 'Invalid CPU/CUDA profile')
    total = 0.
    for shape, count in SHAPES.items():
        item = ops['linear.'+key(shape)]
        require(item['calls'] == count and positive(item['device_us']) and positive(item['cpu_us']),
                'Missing projection events')
        total += item['device_us']
    return total


def attribution(diagnostics):
    # Extrapolation from two full chunks, never added to throughput windows.
    estimates = {}
    for i, name in enumerate(PROBES):
        chunks = prompt(name)//512
        cost = {arm: profile_us(diagnostics[arm][i]['trace'], chunks if i else 1)
                for arm in DIAGNOSTICS}
        elapsed = {arm: diagnostics[arm][i]['prefill_seconds'] for arm in DIAGNOSTICS}
        require(all(map(positive, elapsed.values())), 'Invalid prefill timings')
        gap = elapsed['packed'] - elapsed['bf16']
        excess = (cost['packed'] - cost['dense_qat']) * chunks / 1e6
        # Idealized break-even if the sampled full-chunk linear time were the only change.
        budget = cost['packed'] * chunks / 1e6
        model_gap = diagnostics['packed'][i]['model_seconds'] - diagnostics['bf16'][i]['model_seconds']
        estimates[name] = dict(linear_us=cost, gap=gap, estimated_linear_excess=excess,
                               model_gap=model_gap, estimated_packed_linear_seconds=budget,
                               model_break_even=budget/(budget-model_gap) if budget > model_gap else None,
                               fraction=excess/gap if gap > 0 else None)
    long = estimates[PROBES[1]]
    return dict(estimates=estimates, proceed=long['gap'] > 0 and long['fraction'] >= .5)


def winner(result):
    trials = result['trials']
    require([tuple(r['config']) for r in trials] == list(CONFIGS), 'Incomplete search')
    times = [result['packed_ms'], result['dense_ms']]
    for row in trials:
        if 'ms' in row:
            require(row['control_exact'] and row['bf16_mma'] and row['oracle']['passed']
                    and row['oracle']['atol'] == row['oracle']['rtol'] == .03,
                    'Ineligible kernel timed')
            times.append(row['ms'])
    require(all(len(x) == 7 and all(map(positive, x)) for x in times), 'Invalid timing samples')
    for row in sorted((r for r in trials if 'ms' in r), key=lambda r: median(r['ms'])):
        checks = row['synthetic']
        require(set(checks) == {'random', 'zero', 'cancellation'}, 'Incomplete synthetic checks')
        if all(c['passed'] and c['atol'] == c['rtol'] == .02 for c in checks.values()):
            return row['config']
    return None


def check_window(w, arm, names, fixed, limit, identities):
    require(w['arm'] == arm and w['fixed'] == fixed and positive(w['seconds'])
            and [r['case'] for r in w['rows']] == list(names), 'Invalid window')
    for r in w['rows']:
        name, steps = r['case'], r['steps']
        require(type(steps) is int and 1 <= steps <= 256 and (fixed is None or fixed == steps)
                and identity(r['identity']) and r['prompt'] == prompt(name)
                and r['kv_bytes'] == (prompt(name)+steps-1)*28*4096
                and (r['packed'], r['fast']) == calls(name, steps, arm), 'Execution drift')
        token = (arm if arm == 'bf16' else 'qat', name, fixed)
        require(identities.setdefault(token, r['identity']) == r['identity'], 'Output/cache drift')
        require(set(r) == {'case', 'identity', 'steps', 'prompt', 'kv_bytes', 'packed', 'fast',
                           'peak', 'reserved', 'wait', 'cpu', 'request', 'ttft', 'vision', 'staging',
                           'prefill', 'decode', 'model'}
                and numeric(v for k, v in r.items() if k not in ('case', 'identity'))
                and 0 < r['peak'] <= limit and r['reserved'] >= r['peak']
                and 0 < r['prefill'] <= r['model'] <= r['request'] + .001
                and 0 < r['ttft'] <= r['request'] and (steps == 1 or r['decode'] > 0), 'Invalid resource or time data')
    require(sum(r['request'] for r in w['rows']) <= w['seconds']+.001, 'Overlapping request times')


def decision(rounds):
    results = []
    for arms in rounds:
        times = {arm: sum(w['seconds'] for w in arms[arm] if w['fixed'] is None) for arm in ARMS}
        peaks = {arm: next(w['rows'][0]['peak'] for w in arms[arm]
                           if w['fixed'] is None and w['rows'][0]['case'] == 'videommmu_comprehension-172')
                 for arm in ARMS}
        fixed = {arm: [r for w in arms[arm] if w['fixed'] for r in w['rows']] for arm in ARMS}
        results.append(dict(seconds=times, questions_per_hour={k: 36000/v for k, v in times.items()},
                            fixed_decode_tokens_per_second={
                                arm: sum(r['steps']-1 for r in rows)/sum(r['decode'] for r in rows)
                                for arm, rows in fixed.items()},
                            vs_bf16=times['bf16']/times['fast'],
                            vs_packed=times['packed']/times['fast'],
                            gib_saved=(peaks['bf16']-peaks['fast'])/t.GIB))
    require(len(results) == 2, 'Need both orders')
    memory = all(r['gib_saved'] >= 1 for r in results)
    faster = all(r['vs_packed'] >= MINIMUM for r in results)
    beats_bf16 = all(r['vs_bf16'] >= MINIMUM for r in results)
    return dict(rounds=results, memory=memory, faster_packed=faster, beats_bf16=beats_bf16,
                outcome=('pilot_target' if memory and faster and beats_bf16 else
                         'packed_improvement' if memory and faster else 'reject'))


def schedule(plan):
    for block in BLOCKS:
        yield plan['init']['queues'][block], None
    for name in PROBES:
        yield [name], plan['fixed_tokens']
