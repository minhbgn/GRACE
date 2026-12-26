"""EXP-025. Immutable control receipts and CPU-only decision replay."""
from pathlib import Path
from evaluation.protocols import postquant_images as p, video_trial as t
from evaluation.protocols.postquant_images import require
from experiments.video_inference_optimization.adaptive_audit import positive, numeric, identity
from experiments.packed_w8_speed import study as base
from experiments.packed_w8_speed.backend import SHAPES, key
from experiments.packed_w8_speed.exp024 import evidence as previous
from experiments.packed_w8_speed.exp024.study import CONFIGS, LONG, timing

HERE = Path(__file__).resolve().parent
BUNDLE = p.ROOT/'reports/packed_w8_speed/exp024_20261224T142121Z_20261224T150313_388233Z'
MANIFEST = '93935455c7555d8c2ef49dc89161774b664b5154a70b7f3dfe549dc14e8a7394'
ARMS = ['bf16', 'fast', 'ptq']


def sources():
    return base.sources() | {str(f.relative_to(p.ROOT)): p.audit.sha(f) for f in HERE.glob('*.py')} | {
        str(f.relative_to(p.ROOT)): p.audit.sha(f) for f in (base.HERE/'exp024').glob('*.py')}


def plan(fitted=None):
    from .calibration import validate
    require(p.audit.sha(BUNDLE/'manifest.json') == MANIFEST, 'EXP-024 manifest drift')
    state, _ = previous.payloads(BUNDLE, False)
    prior = state['plan']
    init = base.initialize.plan()
    require(init == prior['init'] and init['video_pipeline']['preset'] == 'B+C2+D'
            and not init['pruning'] and state['decision']['a8_screen'] == 'no_speed_gain',
            'Expected verified EXP-024 controls')
    validate(fitted, init['model_identities']['bf16'])
    return dict(contract='exp025_sq_w8a8_v1' if fitted else 'exp025_rtn_w8a8_v1', sources=sources(), exp024=MANIFEST,
                init=init, controls=state['device']['identities'], winners=prior['winners'], configs=CONFIGS, shapes=prior['shapes'],
                tails=prior['tails'], probes=list(base.PROBES), fixed_tokens=32,
                rounds=[ARMS, ARMS[::-1]], minutes_cap=90, threshold=1.02, minimum_gib_saved=1,
                method=('SmoothQuant' if fitted else 'RTN') + ' from released BF16 SFT', retention=1., fallback=False,
                precision=dict(weights='signed int8 [N,K] per output', activation='signed int8 per token',
                               scales='FP32 absmax/127, floor 1e-30, zero row scale 1',
                               rounding='nearest ties away, clip +/-127', accumulation='full K INT32',
                               output='FP32 dot cast * weight scale * activation scale + bias then BF16',
                               coverage=['full', 'tail', 'decode'], shared=['qkv', 'gate_up']),
                a4='unsupported_native_int4_triton_3_1', calibration=fitted,
                quality_evaluated=False, benchmark_authorized=False)


def expected_counts(names, steps, reuse=True):
    counts = dict(full=sum(base.prompt(n)//512 for n in names),
                  tail=sum(bool(base.prompt(n)%512) for n in names),
                  decode=sum(s-1 for s in steps))
    return {prefix+k: factor*v for prefix, factor in (('', 196), ('encode_', 112 if reuse else 196))
            for k, v in counts.items()}


def select(trials):
    require(set(trials) == set(map(key, SHAPES)), 'Incomplete shape coverage')
    choices = {}
    for name, rows in trials.items():
        eligible = []
        for row, config in zip(rows, CONFIGS, strict=True):
            require(row['config'] == config, 'Wrong integer tile')
            if row == dict(config=config, failure='resources'):
                continue
            require(set(row) == {'config','exact','cubin','signed_mma','encode','scaled_dot','total'}
                    and row['exact'] is True and identity(row['cubin']) and row['signed_mma'] is True,
                    'Unverified kernel')
            timing(row['encode'])
            timing(row['scaled_dot'])
            eligible.append((timing(row['total']), config))
        if eligible:
            choices[name] = min(eligible)[1]
    return choices


def screen(data, plan):
    choices = select(data['trials'])
    if len(choices) != len(SHAPES):
        require(not data['groups'] and not data['launches'], 'Timed an unsupported shape')
        return dict(reason='no_valid_kernel', choices=choices, proceed=False)
    require(data['launches'] == {'_encode': 4, '_w8a8': 7}, 'Missing CUDA launch evidence')
    groups = data['groups']
    require(set(groups) == {'bf16', 'fast', 'independent', 'shared'}, 'Missing matched timings')
    sizes = [512, *plan['tails'], 1]
    for arm, rows in groups.items():
        for row, m in zip(rows, sizes, strict=True):
            fields = {'rows','finite','ms'}
            if arm in ('independent','shared'):
                fields.update(('exact','encodes'))
            require(set(row) == fields and row['rows'] == m and row['finite'] is True, 'Invalid projection sample')
            if arm in ('independent', 'shared'):
                require(row['exact'] is True and row['encodes'] == (4 if arm == 'shared' else 7),
                        'Invalid oracle or reuse count')
            timing(row['ms'])
    # Directly time seven projections with four distinct inputs, then weight by layer count.
    totals = {arm: 28*timing(rows[0]['ms']) for arm, rows in groups.items()}
    proceed = totals['shared'] < totals['fast']
    return dict(reason='faster' if proceed else 'no_speed_gain', choices=choices,
                proceed=proceed, full_ms=totals)


def decision(rounds, result):
    summary = dict(screen=result['reason'], quality_evaluated=False, rounds=[])
    if not result['proceed']:
        return dict(summary, outcome='screen_stop')
    for arms in rounds:
        natural = {a: [w for w in ws if w['fixed'] is None] for a, ws in arms.items()}
        seconds = {a: sum(w['seconds'] for w in ws) for a, ws in natural.items()}
        rows = {a: [r for w in ws for r in w['rows']] for a, ws in natural.items()}
        peaks = {a: next(r['peak'] for r in rs if r['case'] == LONG) for a, rs in rows.items()}
        lengths = {a: [r['steps'] for r in rs] for a, rs in rows.items()}
        prefill = {a: [sum(r['prefill'] for r in w['rows']) for w in ws] for a, ws in natural.items()}
        prefill_vs_bf16 = {name: prefill['bf16'][i]/prefill['ptq'][i] for i, name in enumerate(base.BLOCKS)}
        summary['rounds'].append(dict(prefill_vs_bf16=prefill_vs_bf16, vs_bf16=seconds['bf16']/seconds['ptq'],
                                     vs_fast=seconds['fast']/seconds['ptq'],
                                     gib_saved=(peaks['bf16']-peaks['ptq'])/t.GIB,
                                     matched_steps=lengths['bf16'] == lengths['ptq'] == lengths['fast']))
    passed = all(min(r['vs_bf16'], r['vs_fast']) >= 1.02 and r['gib_saved'] >= 1 for r in summary['rounds'])
    same = all(r['matched_steps'] for r in summary['rounds'])
    return dict(summary, outcome='length_confounded' if not same else 'pilot_target' if passed else 'reject')


def replay(records, plan, limit, incomplete=False):
    tasks = [('screen', None)]
    witnesses, histories, rounds = {}, {a: {} for a in ARMS}, [{}, {}]
    for i, record in enumerate(records):
        require(i < len(tasks) and positive(record['elapsed']), 'Unexpected stage')
        stage, item = tasks[i]
        require(record['stage'] == stage, 'Stage order drift')
        data = record['data']
        require(set(record) == {'elapsed','stage','data'}, 'Extra stage fields')
        allowed = {'screen': {'packed_sha256','pack_seconds','modules','trials','groups','inputs','screen','launches'},
                   'gate': {'inputs','case','trace','exact','logit_max','dispatch','cubins','reference'},
                   'round': {'number','arm','load_seconds','inputs','windows'}}
        require(set(data) == allowed[stage], 'Unexpected stage fields')
        if stage == 'screen':
            require(identity(data['packed_sha256']) and positive(data['pack_seconds'])
                    and data['modules'] == 196, 'Missing export receipt')
            result = screen(data, plan)
            require(data['screen'] == result, 'Projection decision drift')
            if result['proceed']:
                tasks += [('gate', case) for case in plan['probes']]
                tasks += [('round', (j, a)) for j, order in enumerate(plan['rounds']) for a in order]
            names = [plan['probes'][0]]
        elif stage == 'gate':
            names = [item]
            require(data['case'] == item and data['exact'] is True and identity(data['trace'])
                    and data['dispatch'] == expected_counts(names, [2]) and len(data['logit_max']) == 2
                    and numeric(data['logit_max']) and max(data['logit_max']) == 0
                    and len(set(data['cubins'])) >= 4 and all(map(identity, data['cubins']))
                    and data['reference'] == ('fp64' if item == plan['probes'][0] else 'independent'),
                    'Real arithmetic or dispatch drift')
        else:
            number, arm = item
            names = [n for b in base.BLOCKS for n in plan['init']['queues'][b]]
            require(data['number'] == number+1 and data['arm'] == arm and positive(data['load_seconds']),
                    'Arm order drift')
            for w, (cases, fixed) in zip(data['windows'], base.schedule(plan), strict=True):
                require(set(w) == {'arm','fixed','seconds','rows','dispatch'} and w['arm'] == arm, 'Wrong window')
                if arm == 'ptq':
                    require(w['dispatch'] == expected_counts(cases, [r['steps'] for r in w['rows']]),
                            'Integer dispatch drift')
                    # Reuse geometry, KV, prompt, length and per-arm trace checks of the packed control.
                    base.check_window(dict(w, arm='packed'), 'packed', cases, fixed, limit, histories[arm])
                else:
                    require(not w['dispatch'], 'Spurious integer dispatch')
                    base.check_window(w, arm, cases, fixed, limit, histories[arm])
            rounds[number][arm] = data['windows']
        for name, row in zip(names, data['inputs'], strict=True):
            require(set(row) == {'case','identity','seconds'} and row['case'] == name and identity(row['identity']) and positive(row['seconds'])
                    and witnesses.setdefault(name, row['identity']) == row['identity'], 'Changed input')
    if len(records) == len(tasks):
        return decision(rounds, result)
    require(incomplete, 'Incomplete trial')
