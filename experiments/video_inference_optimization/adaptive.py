"""Deterministic unscored video trial. Live dispatch and offline replay share this policy."""
from dataclasses import replace
from functools import cache
from pathlib import Path

from evaluation.protocols import postquant_images as p, postquant_videos as v, video_trial as t
from evaluation.protocols.postquant_images import require
from evaluation.protocols.video_trial_inputs import REFERENCE as A, CANDIDATES

HERE = Path(__file__).resolve().parent
CONTRACT = 'grace_video_adaptive_v1'
REFERENCE_REPORT = (p.ROOT/'reports/video_inference_optimization'/
                    'video_opt_tail_20261221T020531Z_20261221T024644_612921Z/features.json')
REFERENCE_SHA = '8b6e13685bb3a751e88a1735a35b9d926e9a2bdab287f9a50d47ad7fff9471ee'
TRANSFER = ('unpruned_w8', 'dart', 'sparsevlm')
MINIMUM = 1.02
QUEUES = {'tempcompass': (0, 1, 4, 10, 13, 15), 'videomme': (14, 23, 39)}
BLOCKS = {'profile': (t.FIXTURES[1],), 'diagnostic': t.FIXTURES,
          **{s: tuple((s, i) for i in ids) for s, ids in QUEUES.items()},
          'long': (t.FIXTURES[-1],)}
CONFIGS = tuple(replace(A, features_device=g, threads=n, ahead=d)
                for g in (False, True) for n in (1, 2, 4) for d in (False, True))


def label(config):
    require(config in CONFIGS, 'Unapproved combination')
    return '+'.join(filter(None, ('B' if config.features_device else '',
                                  f'C{config.threads}' if config.threads > 1 else '',
                                  'D' if config.ahead else ''))) or 'A'


BY_NAME = {label(c): c for c in CONFIGS}


def describe(c):
    return (f"{label(c)} [features={'GPU' if c.features_device else 'host'}, "
            f"threads={c.threads}, lookahead={'on' if c.ahead else 'off'}]")


def split(config):
    """Compose the frozen single-switch adapters at their actual call boundaries."""
    label(config)
    cpu = A if config.threads == 1 else CANDIDATES[f'threads-{config.threads}']
    model = CANDIDATES['features'] if config.features_device else A
    return cpu, model, config.ahead


@cache
def reference():
    require(p.audit.sha(REFERENCE_REPORT) == REFERENCE_SHA, 'EXP-021 control hash changed')
    return p.read(REFERENCE_REPORT)


def frozen_ids():
    spec = reference()['protocol']
    return dict(bf16=spec['bf16'], w8=spec['w8'], gate=spec['parent_gate'])


def source_map():
    return t.sources() | {str(path.relative_to(p.ROOT)): p.audit.sha(path) for path in (
        HERE/'adaptive.py', HERE/'adaptive_worker.py', HERE/'run_adaptive.py',
        HERE/'adaptive_audit.py', HERE/'parallel_workers.py', HERE/'run_validation.py')}


def key(suite, index):
    return f'{suite}-{index}'


def fixtures(frozen):
    cases = {}
    for suite in dict.fromkeys(s for group in BLOCKS.values() for s, _ in group):
        rows = list(v.job_controls(dict(suite=suite, video_manifest=frozen['videos'][suite])))
        if suite in QUEUES:
            require(tuple(r['source_index'] for r in rows[:len(QUEUES[suite])]) == QUEUES[suite],
                    'Within-suite order changed')
        for row in rows:
            pair = suite, row['source_index']
            if any(pair in group for group in BLOCKS.values()):
                cases[key(*pair)] = dict(row, suite=suite,
                    prompt_sha256=frozen['video_prompt_hashes'][suite][row['index']])
    require(set(cases) == {key(*pair) for group in BLOCKS.values() for pair in group}, 'Missing fixture')
    return cases


@cache
def controls():
    return fixtures(v.screen(p.read(p.STATIC/'protocol.json')))


def plan():
    return dict(contract=CONTRACT, sources=source_map(), cases=controls(),
                control_sha256=REFERENCE_SHA, identities=frozen_ids(),
                blocks={b: [key(*pair) for pair in group] for b, group in BLOCKS.items()},
                configurations={name: c.receipt() for name, c in BY_NAME.items()},
                primary=list(t.METHODS), transfer=list(TRANSFER), minimum_ratio=MINIMUM,
                seed=42, batch=1, fps=2, max_visual_per_group=576, output_cap=256, fixed_tokens=2,
                retention=dict(baseline=1., unpruned_w8=1., fastv=.1, dart=.1, sparsevlm=.1),
                attention='sdpa', precision='bf16', host_gib=48, cores=6, max_minutes=300,
                benchmark_authorized=False, quality_pass=False)


def input_paths(job):
    # One witness per distinct CPU preparation, including the actual producer thread.
    paths = {}
    for name in ['A', *job['configs']]:
        cpu, _, ahead = split(BY_NAME[name])
        paths.setdefault((cpu.threads, ahead), name)
    return list(paths.values())


def fixed_paths(job):
    # C reuses exactly the just-gated B decoder(s) on the same four inputs.
    if job['stage'] == 'C':
        return []
    return ['A', 'B'] if any(BY_NAME[n].features_device for n in job['configs']) else ['A']


def task(method, stage, configs, blocks):
    names = list(dict.fromkeys(map(label, configs)))
    return dict(method=method, stage=stage, configs=names, blocks=list(blocks),
                orders=[] if stage == 'A' else [names, names[::-1]])


def rates(job, rounds, queues=None):
    """Sum elapsed time across queue resets. Never average per-request ratios."""
    count = sum(len(BLOCKS[b]) for b in job['blocks'])
    if queues is not None:
        # A singleton cannot benefit from overlap. Combine its cost with the two
        # matched within-suite windows, keeping round pairing and first/drain time.
        rounds = [q + r for q, r in zip(queues, rounds, strict=True)]
        count += sum(map(len, QUEUES.values()))
    return {name: [3600 * count / sum(w['seconds'] for w in group if w['config'] == name)
                   for group in rounds] for name in job['configs']}


def choose(job, speeds):
    names = job['configs']
    stage = job['stage']
    tests = []

    def beats(candidate, control):
        ratios = [x/y for x, y in zip(speeds[candidate], speeds[control], strict=True)]
        ok = len(ratios) == 2 and all(r >= MINIMUM for r in ratios)
        tests.append(dict(candidate=candidate, control=control, ratios=ratios, passed=ok))
        return ok

    winner = names[0]
    if stage == 'B':
        if beats('B', 'A'):
            winner = 'B'
    elif stage == 'C':
        base, two, four = names
        c2, c4 = beats(two, base), beats(four, base)
        if c4 and (not c2 or beats(four, two)):
            winner = four
        elif c2:
            winner = two
    elif stage == 'D':
        serial, ahead = names[-2:]
        incremental = beats(ahead, serial)
        direct = beats(ahead, 'A') if serial != 'A' else incremental
        serial_ok = serial == 'A' or beats(serial, 'A')
        winner = ahead if incremental and direct else serial if serial_ok else 'A'
    elif stage == 'confirm' and len(names) > 1:
        if beats(names[1], 'A'):
            winner = names[1]
    else:
        require(stage in ('A', 'confirm') and names == ['A'], 'Invalid stage')
    return dict(questions_per_gpu_hour=speeds, tests=tests, carry=winner)


def announce(job, decision, emit):
    prefix = f"[{job['method']} {job['stage']}]"
    for check in decision['tests']:
        gains = ' / '.join(f'{100*(r-1):+.2f}%' for r in check['ratios'])
        emit(f"{prefix} {'PASS' if check['passed'] else 'REJECT'} "
             f"{check['candidate']} vs {check['control']}  {gains}")
    if job['stage'] == 'C':
        for name in job['configs'][1:]:
            if name != decision['carry']:
                emit(f'{prefix} DROP {name}')
    emit(f"{prefix} CARRY {describe(BY_NAME[decision['carry']])}")


def schedule(dispatch):
    """dispatch returns a validated winner. A failed check raises before another dispatch."""
    winners = {}
    for method in t.METHODS:
        dispatch(task(method, 'A', [A], ['profile']))
        base = dispatch(task(method, 'B', [A, CANDIDATES['features']], ['diagnostic']))
        serial = dispatch(task(method, 'C', [base, replace(base, threads=2),
                                            replace(base, threads=4)], ['diagnostic']))
        best = dispatch(task(method, 'D', [A, serial, replace(serial, ahead=True)], QUEUES))
        confirmed = dispatch(task(method, 'confirm', [A, best], ['long']))
        winners[method] = label(confirmed)
    for method in TRANSFER:
        best = BY_NAME[winners['fastv']]
        confirmed = dispatch(task(method, 'confirm', [A, best], [*QUEUES, 'long']))
        winners[method] = label(confirmed)
    return winners
