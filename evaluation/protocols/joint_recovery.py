"""Read-only joint 002 evidence for the separately gated joint 003 queue."""
import json

from evaluation.protocols import postquant_images as p, postquant_videos as v
from evaluation.protocols.postquant_images import require, digest
from evaluation.workers.postquant_images import records

# Complete source maps at GRACE 9f3650a. Pin both and permit only reviewed deltas.
SOURCE_MAPS = {
    'code': '4a2484e03170ee602ba456fed63d528e7fb54209221ae81e6ca0f32c2a71b333',
    'video_code': 'fe7749d0c29576136b059f05f64d1afbde24eb82560bd5526778b38809b67e36',
}
CHANGED = {
    'code': {'evaluation/' + f + '.py' for f in (
        'protocols/postquant_images', 'runners/run_postquant_images', 'workers/postquant_images',
        'audits/export_postquant_images')},
    'video_code': {'evaluation/' + f + '.py' for f in (
        'protocols/postquant_videos', 'workers/postquant_videos', 'tests/check_video_reducers',
        'protocols/video_reducers')},
}
ADDED = {'evaluation/protocols/joint_recovery.py', 'evaluation/audits/joint_sensitivity.py'}
MATRIX_ERROR = 'Global SparseVLM priority matrix exceeds 256 MiB, no rater truncation'


def source_root(root):
    require(root.parent.name == 'postquant_joint_003', 'Expected separate joint 003 destination')
    return p.audit.safe(root.parent.parent, 'postquant_joint_002/full')


def compatible(old, current):
    for field, expected in SOURCE_MAPS.items():
        a, b = old[field], current[field]
        require(digest(a) == expected, 'Unexpected joint 002 source map: ' + field)
        require(set(b) == set(a) | (ADDED if field == 'code' else set())
                and all(a[k] == b[k] for k in set(a) - CHANGED[field]),
                'Unreviewed joint 003 source change: ' + field)
    def scientific(f):
        return {k:x for k,x in f.items() if k not in (*SOURCE_MAPS, 'video_gate_sha256', 'recovery')}
    require('recovery' not in old and old['kind'] == v.CONTRACT and scientific(old) == scientific(current),
            'Joint 002 and 003 protocols differ outside the recovery change')


def failures(attempt, suite, method, manifest, evidence):
    """Only attribute a recorded exception to its active question, never a cancelled peer."""
    status = attempt / 'status.json'
    if not (evidence.root / status).is_file():
        return []
    state = evidence.read(status)
    if state.get('stage') != 'worker_failed':
        return []
    events = evidence.check(attempt / 'events.jsonl')
    index = None
    with events.open() as stream:
        for line in stream:
            event = json.loads(line)
            if event['stage'] in ('request_preprocessing', 'profile_warmup', 'profile_repeat', 'generation_start'):
                index = event['index']
            elif event['stage'] in ('request_complete', 'restored_prefix'):
                index = None
    matrix = MATRIX_ERROR in state.get('message', '')
    if index is None and not matrix:
        return []
    require(type(index) is int and index == state['completed'] and 0 <= index < len(manifest['selected'])
            and state['suite'] == suite and state['method'] == method
            and (not matrix or method.startswith('sparsevlm')), 'Ambiguous joint 002 failed question')
    item = manifest['selected'][index]
    return [dict(suite=suite, method=method, attempt=attempt.name, index=index,
                 source_index=item['index'], question_identity=item['question_identity'],
                 matrix_limit=matrix)]


def inventory(root, current, evidence=None):
    old_root = source_root(root)
    evidence = evidence or p.audit.Evidence(old_root)
    old = evidence.read('protocol.json')
    compatible(old, current)
    gate = p.audit.Evidence(old_root.parent / 'video_gate').read('report.json', old['video_gate_sha256'])
    v.validate_gate(old, gate)
    identity = digest(old)
    cells, failed = {}, []
    for suite, method in p.cells(old):
        prefix = p.cell(suite, method)
        folder = p.audit.safe(old_root, prefix)
        done = p.completion(old_root, old, suite, method, evidence)
        journals = {}
        reported = 0
        for path in sorted(folder.glob('attempt_*')):
            attempt = prefix / p.audit.component(path.name)
            if suite in old['videos']:
                if (path / 'status.json').is_file():
                    reported = max(reported, evidence.read(attempt / 'status.json').get('completed', 0))
                failed.extend(failures(attempt, suite, method, old['videos'][suite], evidence))
            private = attempt / 'private.jsonl'
            if not (old_root / private).exists():
                continue
            job = evidence.read(attempt / 'job.json')
            require(job['protocol_identity'] == identity and job['policy'] == old['policy']
                    and (job['suite'], job['method'], job['model'], job['retention'], job['w8_runtime'])
                    == (suite, method, 'qat_w8', .5, 'packed'), 'Foreign joint 002 attempt')
            evidence.check(private)
            journals[path.name] = evidence.files[str(private)]['sha256']
        # Earlier attempts' private journals are outside the final attempt's
        # completion hash list. Verify their checksums and contiguous coverage too.
        count = sum(1 for _ in records(folder, [identity, suite, method]))
        require(count >= reported and (not done or count == done['count']),
                'Missing saved joint 002 questions: ' + str(prefix))
        require(count <= (p.COUNTS | v.COUNTS)[suite], 'Oversized checkpoint prefix')
        if done or count:
            cells[str(prefix)] = dict(complete=bool(done), count=count, journals=journals,
                protocol_identity=identity, completion_sha256=p.audit.sha(folder/'COMPLETE.json') if done else None)
    evidence.unchanged()
    return dict(protocol_identity=identity, video_gate_sha256=old['video_gate_sha256'], cells=cells,
                failed_questions=failed)


def prepare(root, frozen):
    receipt = inventory(root, frozen)
    frozen['recovery'] = receipt
    cells = receipt['cells']
    print('Joint 002 verified completions:', sum(r['complete'] for r in cells.values()),
          'saved questions:', sum(r['count'] for r in cells.values()),
          'recorded video question failures:', len(receipt['failed_questions']), flush=True)
    if not any(f['matrix_limit'] for f in receipt['failed_questions']):
        print('Warning: no joint 002 matrix failure found in worker status records. Review before running.',
              flush=True)
    for failure in receipt['failed_questions']:
        print('Joint 002 failed question', failure['suite'], failure['method'], failure['index'],
              'matrix_limit', failure['matrix_limit'], flush=True)
    for name, r in cells.items():
        if not r['complete']:
            print('Restore prefix', name, r['count'], flush=True)
