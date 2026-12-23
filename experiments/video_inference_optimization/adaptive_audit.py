"""Validate numeric evidence before dispatch, export, and replay on the receiving machine."""
import math
from pathlib import Path

from evaluation.protocols import postquant_images as p, video_trial as t
from evaluation.protocols.postquant_images import require
from evaluation.protocols.video_trial_profile import summarize, PREFIXES
from evaluation.protocols.video_fastv_contract import require_environment
from . import adaptive as a

audit = p.audit


def positive(x):
    return type(x) in (float, int) and 0 < x < math.inf


def identity(value):
    return isinstance(value, str) and audit.HEX.fullmatch(value)


def numeric(obj):
    return all(type(v) in (int, float) and 0 <= v < math.inf for v in obj)


def profile(check):
    info = check['kernels']
    ops = info['operators']
    require(set(info) == {'operators', 'transfers'} and
            set(info['transfers']) <= {'h2d_count', 'd2h_count', 'h2d_source_bytes', 'd2h_source_bytes'}
            and numeric(info['transfers'].values()) and positive(info['transfers']['h2d_count'])
            and any(k.startswith('aten::_scaled_dot_product') for k in ops), 'Missing transfer/SDPA')
    for k, op in ops.items():
        require(k.startswith(PREFIXES) and op == summarize(op['rows']), 'Profiler summary drift')
    for key in ('trial.DynamicLayer.update', 'trial.QATW8Linear.forward', 'trial.chunk_attention_mask'):
        require(positive(ops[key]['cpu_us']) or positive(ops[key]['device_us']), 'Missing scope cost')
    require(ops['trial.QATW8Linear.forward']['calls'] == check['rows'][0]['packed_calls'],
            'Packed profiler call mismatch')
    summary = check['arithmetic']
    require(identity(summary['checks']) and summary == dict(modules=196, rows=[512]*6+[383, 1],
            checks=summary['checks']), 'Arithmetic coverage mismatch')


TIMES = {'vision_and_embedding_seconds', 'staging_seconds_before_decoder', 'prefill_seconds', 'decode_seconds',
         'model_seconds', 'first_logits_seconds', 'selector_seconds', 'staging_seconds'}
METRICS = TIMES | {'input_visual_tokens', 'output_text_tokens', 'peak_allocated', 'peak_reserved',
                   'packed_calls', 'final_kv_bytes'}
NATURAL = {'cpu_seconds', 'wait_seconds', 'transfer_seconds', 'ttft_seconds', 'request_seconds', 'host_peak_rss'}


def metric(method, row, k, limit, fixed):
    case = a.controls()[k]
    values = METRICS if fixed else METRICS | NATURAL
    require(set(row) == values | {'identity', 'events', 'config' if fixed else 'case'}
            and numeric(row[x] for x in values) and identity(row['identity'])
            and 0 < row['peak_allocated'] <= limit and row['peak_reserved'] >= row['peak_allocated']
            and row['model_seconds'] > 0 and row['first_logits_seconds'] > 0
            and type(row['output_text_tokens']) is int and 1 <= row['output_text_tokens'] <= 256
            and (row['packed_calls'] == 0 if method == 'baseline' else row['packed_calls'] > 0),
            'Memory, timing, trace or packed execution failure')
    if fixed:
        require(row['output_text_tokens'] == 2, 'Wrong fixed length')
    else:
        require(row['case'] == k and 0 < row['host_peak_rss'] <= 48*t.GIB and row['cpu_seconds'] > 0
                and 0 < row['ttft_seconds'] <= row['request_seconds'] and math.isclose(
                    row['ttft_seconds'], row['wait_seconds']+row['transfer_seconds']+row['first_logits_seconds']),
                'Invalid request timing or case order')
    n = case['original_input_visual_tokens']
    layers = [n]*28
    if method == 'fastv':
        n = max(1, round(n*.1))
        layers[2:] = [n]*26
    schedule = {'dart': [1], 'sparsevlm': [1, 5, 14]}.get(method, [])
    require([e['layer'] for e in row['events']] == schedule, 'Reducer stages changed')
    for e in row['events']:
        require(set(e) == {'before', 'after', 'layer', 'clusters', 'recycled'} and numeric(e.values())
                and e['before'] == n and 0 < e['after'] <= n
                and 0 <= e['clusters'] <= e['recycled'] <= n and e['clusters'] <= e['after']
                and (method == 'sparsevlm' or not e['recycled']), 'Invalid reducer budget')
        n = e['after']
        layers[e['layer']+1:] = [n]*(27-e['layer'])
    final = sum(layers) + 28*(case['input_text_tokens']+row['output_text_tokens']-1)
    require(n == row['input_visual_tokens'] and row['final_kv_bytes'] == final*4096,
            'Token or physical cache mismatch')


class Validator:
    def __init__(self, limit):
        self.limit = limit
        self.identities = {}
        self.queues = {}
        for method in t.METHODS:
            prior = a.reference()[method]
            for i, pair in enumerate(t.FIXTURES):
                k = a.key(*pair)
                self.bind(method, k, 'fixed', (prior['checks'][i]['reference']['identity'], []))
                self.bind(method, k, 'natural', (prior['rounds'][0]['reference']['rows'][i]['identity'], []))

    def bind(self, method, k, mode, value):
        require(self.identities.setdefault((method, k, mode), value) == value,
                f'{method} {k} {mode} parity failure')

    def evaluate(self, job, evidence):
        method, stage = job['method'], job['stage']
        groups = {b: [a.key(*pair) for pair in a.BLOCKS[b]] for b in job['blocks']}
        keys = sum(groups.values(), [])
        require(set(evidence) == {'inputs', 'checks', 'rounds'} and
                set(evidence['inputs']) == set(a.input_paths(job)), 'Missing CPU coverage')
        for rows in evidence['inputs'].values():
            for k, row in zip(keys, rows, strict=True):
                require(set(row) == {'case', 'identity', 'seconds'} and row['case'] == k and
                        positive(row['seconds']) and identity(row['identity']), 'Invalid input witness')
                self.bind(method, k, 'processor', row['identity'])
        paths = a.fixed_paths(job)
        for k, check in zip(keys if paths else [], evidence['checks'], strict=True):
            fields = {'case', 'rows'}
            require(check['case'] == k, 'Wrong fixed fixture')
            for name, row in zip(paths, check['rows'], strict=True):
                require(row['config'] == name, 'Wrong fixed path')
                metric(method, row, k, self.limit, True)
                self.bind(method, k, 'fixed', (row['identity'], row['events']))
            if len(paths) > 1:
                diff = check['max_abs']
                require(diff == dict(positions=0, mask=0, features=[0]*4, logits=diff['logits']) and
                        len(diff['logits']) == 2 and numeric(diff['logits']), 'Tensor parity failure')
                scaled = check['scaled_logit_error']
                require(len(scaled) == 2 and numeric(scaled)
                        and max(scaled) <= (.01 if method == 'baseline' else .03)
                        and all(x <= y for x, y in zip(scaled, diff['logits'], strict=True)),
                        'Fixed logit tolerance exceeded')
                fields.update(('max_abs', 'scaled_logit_error'))
            if method == 'fastv' and stage == 'A':
                profile(check)
                fields.update(('arithmetic', 'kernels'))
            require(set(check) == fields, 'Invalid fixed evidence')
        rounds = evidence['rounds']
        for order, windows in zip(job['orders'], rounds, strict=True):
            expected = [(name, block) for name in order for block in groups]
            for (name, block), w in zip(expected, windows, strict=True):
                require(set(w) == {'block', 'config', 'seconds', 'rows'} and
                        (w['config'], w['block']) == (name, block) and positive(w['seconds']),
                        'Missing or reordered timing window')
                for k, row in zip(groups[block], w['rows'], strict=True):
                    metric(method, row, k, self.limit, False)
                    self.bind(method, k, 'natural', (row['identity'], row['events']))
                require(sum(r['request_seconds'] for r in w['rows']) <= w['seconds'] + .001,
                        'Window shorter than measured requests')
        if stage == 'D':
            self.queues[method] = rounds
        queues = self.queues[method] if stage == 'confirm' and method in t.METHODS else None
        return a.choose(job, a.rates(job, rounds, queues) if rounds else {})


class Partial(Exception):
    pass


def replay(records, limit, emit=None, failed_job=None):
    validator = Validator(limit)
    count = 0

    def dispatch(job):
        nonlocal count
        if count == len(records):
            require(failed_job is None or job == failed_job, 'Wrong interrupted stage')
            raise Partial
        record = records[count]
        require(record['job'] == job and set(record) == {'job', 'evidence', 'decision', 'elapsed'},
                'Unexpected branch or stage')
        decision = validator.evaluate(job, record['evidence'])
        require(record['decision'] == decision and positive(record['elapsed']), 'Decision drift')
        if emit:
            a.announce(job, decision, emit)
        count += 1
        return a.BY_NAME[decision['carry']]

    try:
        winners = a.schedule(dispatch)
    except Partial:
        return None
    require(len(records) == count and failed_job is None, 'Unexpected trailing records')
    return winners


def validate(state, records, emit=None):
    require(state['plan'] == a.plan(), 'Plan or source drift')
    run = state['run']
    require(set(run) == {'minutes', 'gpu', 'checkouts'} and 0 < run['minutes'] <= 300 and run['gpu'] >= 0
            and set(run['checkouts']) == {'GRACE', 'LLMC', 'Distillation'}, 'Invalid run settings')
    for checkout in run['checkouts'].values():
        require(set(checkout) == {'source_commit', 'dirty'} and type(checkout['dirty']) is bool
                and len(checkout['source_commit']) == 40 and int(checkout['source_commit'], 16) >= 0,
                'Invalid checkout')
    device = state['device']
    limit = 0
    if device:
        limit = min(36*t.GIB, int(.9*device['total']))
        require(set(device) == {'total', 'limit', 'environment', 'identities', 'gpu_uuid_hash', 'packages'}
                and limit == device['limit'] > 0 and identity(device['gpu_uuid_hash'])
                and set(device['identities']) == {'preflight', 'policy', 'bf16', 'w8', 'gate', 'videos'}
                and all(device['identities'][k] == h for k, h in a.frozen_ids().items())
                and all(identity(h) for h in device['identities'].values()), 'Invalid device or provenance')
        expected = p.read(p.SMOKE/'gate.json')['environment']
        require_environment(device['environment'], expected)
        require(set(device['environment']) == set(expected) and
                device['environment']['python'] == expected['python'] and
                type(device['environment']['cudnn']) is int, 'Unexpected runtime metadata')
        require(device['packages'] == p.read(p.SMOKE/'protocol.json')['environment']['packages'],
                'Dependency drift')
    require(not records or device, 'Missing device receipt')
    failure = state['failure']
    if failure is not None:
        require(set(failure) == {'kind', 'job'} and failure['kind'] in
                {'interrupted', 'timeout', 'validation', 'worker', 'supervisor'}, 'Invalid failure receipt')
    winners = replay(records, limit, emit, failure['job'] if failure else None)
    status = state['exit']
    require(set(status) == {'elapsed', 'host_peak', 'device_peak_sampled', 'compute_samples', 'status'}
            and positive(status['elapsed']) and set(state) ==
            {'plan', 'run', 'device', 'exit', 'status', 'failure', 'winners', 'completed'},
            'Invalid exit or manifest')
    require(len(records) == state['completed'] and
            numeric(status[k] for k in ('host_peak', 'compute_samples', 'device_peak_sampled'))
            and (status['status'] is None or type(status['status']) is int), 'Stage count or exit metrics drift')
    if state['status'] == 'complete':
        require(winners is not None and winners == state['winners'] and failure is None
                and status['status'] == 0 and status['elapsed'] <= run['minutes']*60
                and 0 < status['host_peak'] <= 48*t.GIB and status['compute_samples'] > 0
                and 0 < status['device_peak_sampled'] < .9*device['total'], 'Incomplete or unsafe run')
    else:
        require(state['status'] == 'incomplete' and state['failure'] and state['winners'] is None,
                'Incomplete run cannot recommend a configuration')


def inventory(path):
    return dict(bytes=path.stat().st_size, sha256=audit.sha(path))


def verify(folder, emit=print):
    require(not folder.is_symlink(), 'Symlink bundle')
    path = audit.safe(folder, 'manifest.json')
    total = path.stat().st_size
    require(total <= audit.MAX_FILE, 'Oversized manifest')
    state = p.read(path)
    files = state.pop('files')
    require(type(state['completed']) is int and 0 <= state['completed'] <= 13
            and set(files) == {f'stage-{i:02}.json' for i in range(state['completed'])} and
            {x.name for x in folder.iterdir()} == {'manifest.json', *files}, 'Invalid inventory')
    records = []
    for name in sorted(files):
        path = audit.safe(folder, name)
        size = path.stat().st_size
        total += size
        require(size <= audit.MAX_FILE and total <= audit.MAX_TOTAL and inventory(path) == files[name],
                'Payload size or hash mismatch')
        records.append(p.read(path))
    validate(state, records, emit)
    if state['failure']:
        emit(f"STOP {state['failure']}")
    emit(f"{state['status']}  {len(records)}/13 stages  recommendations={state['winners']}")
    return state


def export(root):
    state = p.read(audit.safe(root, 'result.json'))
    files = state.pop('files')
    require(type(state['completed']) is int and 0 <= state['completed'] <= 13
            and set(files) == {f'stage-{i:02}.json' for i in range(state['completed'])}, 'Private inventory')
    records = []
    for name in sorted(files):
        path = audit.safe(root, name)
        require(inventory(path) == files[name], 'Private stage hash changed')
        record = p.read(path)
        if record['job']['method'] == 'fastv' and record['job']['stage'] == 'A':
            receipt = record['evidence']['checks'][0]['arithmetic']
            require(p.digest(p.read(audit.safe(root, 'arithmetic.json'))) == receipt['checks'],
                    'Private arithmetic hash mismatch')
        records.append(record)
    validate(state, records)
    folder = audit.safe(p.ROOT, Path('reports/video_inference_optimization') / audit.default_bundle_name(root))
    folder.mkdir(parents=True, exist_ok=False)
    for name, record in zip(sorted(files), records, strict=True):
        t.write(folder/name, record)
    t.write(folder/'manifest.json', dict(state, files=files))
    verify(folder)
    print('Review bundle', folder, flush=True)
    return folder
