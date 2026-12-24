"""EXP-024 fixed scope and decisions. No CUDA imports in plan, export or replay."""
from pathlib import Path
from statistics import median

from evaluation.protocols import postquant_images as p, video_trial as t
from evaluation.protocols.postquant_images import require
from experiments.video_inference_optimization.adaptive_audit import positive, numeric, identity
from .. import study as base, evidence as previous
from ..backend import SHAPES, key

HERE = Path(__file__).resolve().parent
BUNDLE = p.ROOT/'reports/packed_w8_speed/native_w8_20261224T084906Z_20261224T093106_139567Z'
MANIFEST = 'd8f6bf69215fb2a0783d5d55113cc8831feccf4947b3f7abd80d5b9a40255d6c'
CONFIGS = [[64, 64, 4], [64, 128, 4], [128, 64, 4], [128, 128, 8]]
ARMS = ['bf16', 'fast', 'tail', 'a8']
CHUNKS = [1, 64, 128]
LONG = 'videommmu_comprehension-172'


def sources():
    files = [HERE/(name+'.py') for name in ('run', 'worker', 'kernels', 'backend', 'study', 'evidence', 'report')]
    return base.sources() | {str(f.relative_to(p.ROOT)): p.audit.sha(f) for f in files}


def plan():
    require(p.audit.sha(BUNDLE/'manifest.json') == MANIFEST, 'EXP-023 manifest drift')
    state, records = previous.payloads(BUNDLE, False)
    require(state['decision']['outcome'] == 'packed_improvement', 'Incomplete EXP-023')
    init = state['plan']['init']
    winners = {r['data']['shape']: r['data']['winner'] for r in records if r['stage'] == 'tune'}
    require(all(c[2] == 32 and c[5] == 2 for c in winners.values()), 'Unexpected tail configuration')
    names = [name for block in base.BLOCKS for name in init['queues'][block]]
    return dict(contract='native_w8_group128_v2', init=init, sources=sources(), exp023=MANIFEST,
                winners=winners, configs=CONFIGS, chunks=CHUNKS, tails=[base.prompt(n)%512 for n in names],
                probes=list(base.PROBES), fixed_tokens=32, rounds=[ARMS, ARMS[::-1]], minutes_cap=90,
                shapes={key(s): n for s, n in SHAPES.items()}, threshold=1.02, minimum_gib_saved=1,
                a8=dict(activation='per-token absmax/127, nearest ties away, zero scale=1, floor=1e-30',
                        weights='signed int8, K groups of 128', partial='int32', reduction='fp32',
                        output='bf16', rows=512, tail='masked W8A16', decode='original W8A16'),
                quality_evaluated=False, benchmark_authorized=False)


def valid_oracle(check, rtol, atol):
    return (check.get('passed') is True and check['finite'] and check['rtol'] == rtol and check['atol'] == atol
            and check['actual_dtype'] == check['expected_dtype'] == 'torch.bfloat16'
            and check['mismatched_elements'] == 0 and numeric([check['max_abs'], check['rms']]))


def timing(samples):
    require(len(samples) == 7 and all(map(positive, samples)), 'Invalid timing samples')
    return median(samples)


def screen(results, plan):
    require(set(results) == set(plan['shapes']), 'Shape coverage')
    choices = {}
    fast = integer = old = new = 0.
    for shape, count in SHAPES.items():
        name = key(shape)
        row = results[name]
        require(row['codes_exact'] and row['workspace'] == 512*(shape[0]+4), 'Activation drift')
        fast += count*timing(row['fast'])
        timing(row['quant'])
        for size, tail in zip(plan['tails'], row['tails'], strict=True):
            require(tail['exact'] and tail['rows'] == size and valid_oracle(tail['oracle'], .03, .03),
                    'Partial arithmetic drift')
            old += count*timing(tail['old'])
            new += count*timing(tail['new'])
        eligible = []
        for cfg, trial in zip(CONFIGS, row['trials'], strict=True):
            require(trial['config'] == cfg, 'Tile search drift')
            if 'failure' in trial:
                require(trial == dict(config=cfg, failure='resources'), 'Unexpected trial failure')
                continue
            passed = trial['int8_mma'] and valid_oracle(trial['oracle'], .01, .001)
            require(type(passed) is bool and passed == ('total' in trial), 'Ineligible integer timing')
            if passed:
                timing(trial['scaled_dot'])
                eligible.append((timing(trial['total']), cfg))
        if eligible:
            cost, choices[name] = min(eligible, key=lambda pair: pair[0])
            integer += count*cost
    complete = len(choices) == len(SHAPES)
    return dict(choices=choices, fast_ms=fast, integer_ms=integer if complete else None,
                old_tail_ms=old, new_tail_ms=new, proceed=complete and integer < fast,
                reason='no_valid_kernel' if not complete else 'faster' if integer < fast else 'no_speed_gain')


def candidates(screen):
    return ['tail', 'a8'] if screen['proceed'] else ['tail']


def orders(plan, screen):
    return [[a for a in order if a != 'a8' or screen['proceed']] for order in plan['rounds']]


def counts(audit):
    return {k: audit.get(k, 0) for k in ('integer_calls', 'tail_calls')}


def check_dispatch(window):
    arm = window['arm']
    full = sum(r['prompt']//512 for r in window['rows'])
    tails = sum(1 for r in window['rows'] if r['prompt']%512 > 1)
    require(window['dispatch'] == dict(integer_calls=196*full if arm == 'a8' else 0,
            tail_calls=196*tails if arm in ('tail','a8') else 0), 'Prefill dispatch mismatch')


def validate_gate(data, name, arm):
    packed, full = base.calls(name, 2, 'fast')
    require(data['arm'] == arm and name == data['case'] and identity(data['witness'])
            and identity(data['control']) and identity(data['fast']) and data['tails'] == 196
            and data['packed'] == packed and data['optimized'] == full
            and data['integer'] == (full if arm == 'a8' else 0), 'Gate dispatch drift')
    if arm == 'tail':
        previous.validate_gate(data, name)
    else:
        require(data['features_exact'] and len(data['oracle']) == (196 if name == base.PROBES[0] else 0)
                and all(valid_oracle(c, .01, .001) for c in data['oracle'])
                and len(data['logits']) == 2 and all(c['finite'] and numeric([c['max_abs'], c['rms']])
                                                    for c in data['logits']), 'A8 gate drift')


def decision(rounds, screen):
    require(len(rounds) == 2, 'Two rounds required')
    results = {}
    for arm in candidates(screen):
        rows = []
        for windows in rounds:
            seconds = {a: sum(w['seconds'] for w in ws if w['fixed'] is None) for a, ws in windows.items()}
            peaks = {a: next(r['peak'] for w in ws if w['fixed'] is None for r in w['rows']
                             if r['case'] == LONG) for a, ws in windows.items()}
            lengths = {a: [r['steps'] for w in ws if w['fixed'] is None for r in w['rows']]
                       for a, ws in windows.items()}
            rows.append(dict(vs_bf16=seconds['bf16']/seconds[arm], vs_fast=seconds['fast']/seconds[arm],
                             vs_tail=seconds['tail']/seconds[arm], gap_s=seconds[arm]-seconds['bf16']/1.02,
                             gib_saved=(peaks['bf16']-peaks[arm])/t.GIB,
                             matched_steps=lengths['bf16'] == lengths['fast'] == lengths[arm]))
        memory = all(r['gib_saved'] >= 1 for r in rows)
        speed = all(min(r['vs_bf16'], r['vs_fast']) >= 1.02 for r in rows)
        matched = all(r['matched_steps'] for r in rows)
        results[arm] = dict(rounds=rows, memory=memory, speed=speed, matched_steps=matched,
                            outcome='reject' if not (memory and speed) else
                            'pilot_target' if matched else 'length_confounded')
    return dict(candidates=results, a8_screen=screen['reason'], quality_evaluated=False)


def validate_diagnostic(data, item):
    vision = data['vision']
    require(data['arm'] == item and vision['groups'] == base.a.controls()[LONG]['groups']
            and positive(vision['group_cuda_us']) and 0 <= vision['group_copy_us'] <= vision['group_cuda_us'],
            'Vision profile drift')
    flags = [False, True, True, False] if item == 'bf16' else [False, False]
    for extra, row in zip(flags, vision['runs'], strict=True):
        require(row['extra'] is extra and all(positive(row[k]) for k in ('wall','thread','stream_ms')),
                'Vision order drift')
    for chunk, trace in zip(CHUNKS, data['traces'], strict=True):
        base.profile_us(trace, chunk)


def replay(records, plan, limit, incomplete=False):
    tasks = [('diagnostic', a) for a in ARMS[:2]] + [('tune', None)]
    expected, controls, identities = {}, {}, {'a8': {}, 'controls': {}}
    rounds = [{}, {}]
    for i, record in enumerate(records):
        require(i < len(tasks), 'Unexpected trailing stage')
        stage, item = tasks[i]
        require(stage == record['stage'] and positive(record['elapsed']), 'Unexpected stage')
        data = record['data']
        if stage == 'tune':
            result = screen(data['results'], plan)
            require(result == data['screen'], 'Screen drift')
            tasks += [('gate', (arm, n)) for arm in candidates(result) for n in base.PROBES]
            tasks += [('round', (number, a)) for number, order in enumerate(orders(plan, result)) for a in order]
            continue
        if stage == 'gate':
            arm, name = item
            validate_gate(data, name, arm)
            require(expected.setdefault(name, data['witness']) == data['witness'] and
                    controls.setdefault(name, data['control']) == data['control'], 'Gate input or control drift')
            continue
        if stage == 'diagnostic':
            names = [LONG, base.PROBES[1]]
            validate_diagnostic(data, item)
        else:
            number, arm = item
            names = [n for block in base.BLOCKS for n in plan['init']['queues'][block]]
            require(data['arm'] == arm and data['number'] == number+1, 'Arm order drift')
            history = identities['a8' if arm == 'a8' else 'controls']
            for w, (cases, fixed) in zip(data['windows'], base.schedule(plan), strict=True):
                require(w['arm'] == arm, 'Window arm mismatch')
                check_dispatch(w)
                mapped = 'bf16' if arm == 'bf16' else 'fast'
                base.check_window(dict(w, arm=mapped), mapped, cases, fixed, limit, history)
            rounds[number][arm] = data['windows']
        for name, r in zip(names, data['inputs'], strict=True):
            require(r['case'] == name and identity(r['identity']) and positive(r['seconds'])
                    and expected.setdefault(name, r['identity']) == r['identity'], 'Input drift')
    if len(records) == len(tasks):
        return decision(rounds, result)
    require(incomplete, 'Missing required stages')
