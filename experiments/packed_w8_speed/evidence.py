"""Replay the staged decisions from bounded numeric payloads, including interrupted attempts."""
from pathlib import Path
import re

from evaluation.protocols import postquant_images as p, video_trial as t
from evaluation.protocols.postquant_images import require
from evaluation.protocols.video_fastv_contract import require_environment
from experiments.video_inference_optimization.adaptive_audit import identity, inventory, numeric, positive
from . import study
from .backend import SHAPES, key

audit = p.audit


def validate_gate(data, name):
    require(data['case'] == name and identity(data['fast']) and data['control'] == data['fast']
            and data['optimized'] == study.calls(name, 2, 'fast')[1], 'Invalid parity or call count')
    study.profile_us(data['trace'], 1 if name == study.PROBES[0] else study.prompt(name)//512)
    diff = data['differences']
    require(diff['positions'] == diff['mask'] == 0 and diff['features'] == [0]*4
            and len(data['logits']) == 2 and diff['logits'] == [c['max_abs'] for c in data['logits']]
            and all(c['passed'] and c['finite'] and c['atol'] == c['rtol'] == .03
                    for c in data['logits']), 'Invalid fixed parity')
    if name != study.PROBES[0]:
        return
    records = data['records']
    rows = [512, 512, study.prompt(name) % 512, 1]
    expected = {f'model.language_model.layers.{i}.{path}' for i in range(28)
                for path in ('self_attn.q_proj', 'self_attn.k_proj', 'self_attn.v_proj', 'self_attn.o_proj',
                             'mlp.gate_proj', 'mlp.up_proj', 'mlp.down_proj')}
    require(set(records) == expected and data['arithmetic'] ==
            dict(modules=196, rows=rows, checks=p.digest(records)), 'Unexpected arithmetic receipt')
    for calls in records.values():
        require([r['input_shape'][-2] for r in calls] == rows, 'Incomplete arithmetic shapes')
        for call in calls:
            for field, tolerance in [('weight_reconstruction', 0), ('packed_vs_fp32', .03)]:
                result = call[field]
                require(result['passed'] and result['finite'] and result['mismatched_elements'] == 0
                        and result['actual_dtype'] == result['expected_dtype'] == 'torch.bfloat16'
                        and result['atol'] == result['rtol'] == tolerance, 'Arithmetic drift')


def replay(records, plan, limit, incomplete=False):
    expected, identities, probes, rounds = {}, {}, {}, [{}, {}]
    tasks = [('diagnostic', arm) for arm in study.DIAGNOSTICS] + [('attribution', None)]
    tasks += [('tune', key(s)) for s in SHAPES] + [('gate', name) for name in study.PROBES]
    tasks += [('round', (i, arm)) for i, order in enumerate(plan['rounds']) for arm in order]
    require(len(records) <= len(tasks), 'Unexpected trailing stages')
    for i, record in enumerate(records):
        stage, item = tasks[i]
        require(record['stage'] == stage and positive(record['elapsed']), 'Stage order or interval drift')
        data = record['data']
        if stage == 'diagnostic':
            require(data['arm'] == item and len(data['probes']) == 2, 'Missing diagnostic')
            for name, row in zip(study.PROBES, data['probes'], strict=True):
                require(name == row['case'] and row['output_text_tokens'] == 2
                        and row['packed_calls'] == study.calls(name, 2, item)[0]
                        and 0 < row['peak_allocated'] <= limit and identity(row['identity'])
                        and identity(row['witness']) and expected.setdefault(name, row['witness']) == row['witness'],
                        'Diagnostic arm or input mismatch')
            probes[item] = data['probes']
        elif stage == 'attribution':
            require(data == study.attribution(probes), 'Bottleneck decision drift')
            if not data['proceed']:
                require(len(records) == i+1, 'Unexpected tuning after stop')
                return dict(outcome='insufficient_attribution')
        elif stage == 'tune':
            require(data['shape'] == item and data['winner'] == study.winner(data)
                    and (data['winner'] or incomplete and i+1 == len(records)), 'Kernel selection drift')
        elif stage == 'gate':
            validate_gate(data, item)
        else:
            number, arm = item
            require(data['arm'] == arm and data['number'] == number+1, 'Arm order drift')
            names = [name for block in study.BLOCKS for name in plan['init']['queues'][block]]
            for name, r in zip(names, data['inputs'], strict=True):
                require(r['case'] == name and identity(r['identity']) and positive(r['seconds'])
                        and expected.setdefault(name, r['identity']) == r['identity'], 'Input drift')
            for w, (cases, fixed) in zip(data['windows'], study.schedule(plan), strict=True):
                study.check_window(w, arm, cases, fixed, limit, identities)
            rounds[number][arm] = data['windows']
    if len(records) == len(tasks):
        return study.decision(rounds)
    require(incomplete, 'Missing required stages')


def validate(state, records):
    require(set(state) == {'plan', 'run', 'device', 'exit', 'decision', 'failure', 'files'}
            and state['plan'] == study.plan(), 'Invalid plan or source drift')
    run, device, status = state['run'], state['device'], state['exit']
    require(set(run) == {'gpu', 'minutes', 'checkouts'} and run['gpu'] >= 0 and 1 <= run['minutes'] <= 180
            and set(run['checkouts']) == {'GRACE', 'LLMC', 'Distillation'}
            and all(set(c) == {'source_commit', 'dirty'} and type(c['dirty']) is bool
                    and re.fullmatch('[a-f0-9]{40}', c['source_commit']) for c in run['checkouts'].values()),
            'Invalid checkout or budget')
    require(set(status) == {'elapsed', 'host_peak', 'device_peak_sampled', 'compute_samples', 'status'}
            and positive(status['elapsed']) and numeric(status[k] for k in
            ('host_peak', 'device_peak_sampled', 'compute_samples'))
            and (status['status'] is None or type(status['status']) is int), 'Exit telemetry drift')
    require(not records or device, 'Missing device')
    if device:
        expected = p.read(p.SMOKE/'gate.json')['environment']
        require_environment(device['environment'], expected)
        ids = device['identities']
        require(set(device) == {'limit', 'total', 'gpu_uuid_hash', 'identities', 'environment', 'packages'}
                and set(ids) == {'preflight', 'videos', 'policy', 'bf16', 'w8', 'gate'}
                and all(identity(v) for v in ids.values()) and identity(device['gpu_uuid_hash'])
                and all(ids[k] == v for k, v in state['plan']['init']['model_identities'].items())
                and 0 < device['limit'] == min(int(.9*device['total']), 36*t.GIB)
                and device['environment'] == expected
                and device['packages'] == p.read(p.SMOKE/'protocol.json')['environment']['packages'],
                'Runtime or identity mismatch')
    failure = state['failure']
    result = replay(records, state['plan'], device['limit'] if device else 0, failure is not None)
    if failure is not None:
        require(failure in {'timeout', 'interrupted', 'worker', 'supervisor'} and state['decision'] is None,
                'Invalid incomplete receipt')
    else:
        require(status['status'] == 0 and status['compute_samples'] > 0 and result == state['decision']
                and status['host_peak'] <= 48*t.GIB and status['device_peak_sampled'] < .9*device['total'],
                'Invalid completion or decision')


def payloads(root, private):
    require(not root.is_symlink(), 'Symlink root')
    path = audit.safe(root, 'result.json' if private else 'manifest.json')
    size = path.stat().st_size
    require(size <= audit.MAX_FILE, 'Oversized manifest')
    state = p.read(path)
    files = state['files']
    require(len(files) <= 16 and set(files) == {f'stage-{i:02}.json' for i in range(len(files))},
            'Noncontiguous inventory')
    if not private:
        require({x.name for x in root.iterdir()} == {'manifest.json', *files}, 'Unexpected files')
    records = []
    for name in sorted(files):
        path = audit.safe(root, name)
        size += path.stat().st_size
        require(size <= audit.MAX_TOTAL and path.stat().st_size <= audit.MAX_FILE
                and inventory(path) == files[name], 'Size or hash mismatch')
        records.append(p.read(path))
    validate(state, records)
    return state, records


def verify(folder):
    state, records = payloads(folder, False)
    print('Verified', len(records), 'stages', state['decision'] or state['failure'], flush=True)
    return state


def export(root):
    state, records = payloads(root, True)
    folder = audit.safe(p.ROOT, Path('reports/packed_w8_speed') / audit.default_bundle_name(root))
    folder.mkdir(parents=True, exist_ok=False)
    for name, record in zip(sorted(state['files']), records, strict=True):
        t.write(folder/name, record)
    t.write(folder/'manifest.json', state)
    verify(folder)
    print('Review bundle', folder, flush=True)
    return folder
