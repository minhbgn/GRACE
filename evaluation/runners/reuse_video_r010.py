#!/usr/bin/env python3
"""Preview or stage verified answers from the original r010 queue before the 50-question gate."""
import argparse
from contextlib import ExitStack
import fcntl
import os
from pathlib import Path
import sys
import tempfile

if __package__ in (None, ''):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from evaluation.protocols import postquant_images as p, postquant_videos as v
from evaluation.protocols.postquant_images import digest, require
from evaluation.workers.postquant_images import append_record, records

OLD = 'postquant_videos_bf16_w8_r010'
NEW = OLD + '_videommmu50'
# Same evaluator at eec5486 and e769d5f. Only the controller, sample handling,
# journal integration, preflight identity receipt and export have changed.
OLD_MAPS = dict(code='0169d43e2697859e0c52ba68ad7b682bdcf335c77e4a3ae786098a564f4a24ca',
                video_code='fc163805a46097d0956e4037b5f731c371013cc78506b9eda1c409d332f6c17c')
REVIEWED = {'evaluation/' + path + '.py' for path in (
    'audits/export_postquant_images', 'protocols/postquant_images', 'protocols/postquant_video_worker',
    'protocols/postquant_videos', 'runners/run_postquant_images', 'workers/postquant_videos')}


def compatible(old, current, previous):
    require(old['kind'] == p.FOLLOWUP_CONTRACT and old.get('video_only') is True
            and old['retention'] == .10 and 'videommmu_50' not in old
            and current.get('videommmu_50') is True, 'Expected original r010 video queue and new screen')
    for field, expected in OLD_MAPS.items():
        a, b = old[field], current[field]
        require(digest(a) == expected and a.keys() == b.keys()
                and all(a[k] == b[k] for k in a.keys() - REVIEWED), 'Unreviewed source change: ' + field)
    for key in ('videos', 'video_prompt_hashes'):
        require(old[key] == previous[key], 'Original Static 004 sample drift: ' + key)
    require(all(current[k] == x for k,x in v.screen(previous).items()), 'Unexpected target selection')
    for suite, prompts in old['video_prompt_hashes'].items():
        check = old['video_preflight'][suite]
        require(check['status'] == 'passed' and check['requests'] == len(prompts)
                and check['prompt_identity'] == digest(prompts), 'Original preflight mismatch')
    # Compare every remaining field including both checkpoints, paths, environment,
    # reducer settings, precision, prompt/generation policy and data receipts.
    ignore = {*OLD_MAPS, 'videos', 'video_prompt_hashes', 'video_preflight',
              'videommmu_50', 'video_gate_sha256'}
    for key in sorted((old.keys() | current.keys()) - ignore):
        require(key in old and key in current and old[key] == current[key],
                'Old and new inference protocols differ: ' + key)


def snapshot_file(suite, method):
    return Path(suite)/method/'attempt_import/private.jsonl'


def collect_cell(evidence, old, identity, current, suite, method, stage):
    prefix = p.cell(suite, method, old)
    folder = p.audit.safe(evidence.root, prefix)
    done = p.completion(evidence.root, old, suite, method, evidence)
    manifest = old['videos'][suite]
    selected = current['videos'][suite]['selected']
    journals = {}
    for path in sorted(folder.glob('attempt_*')):
        attempt = prefix / p.audit.component(path.name)
        private = attempt/'private.jsonl'
        if not p.audit.safe(evidence.root, private).exists():
            continue
        job = evidence.read(attempt/'job.json')
        require(job['protocol_identity'] == identity and (job['suite'], job['method']) == (suite, method)
                and job['video_manifest'] == manifest and not job.get('prior')
                and job['video_prompt_hashes'] == old['video_prompt_hashes'][suite], 'Foreign source attempt')
        p.check_arm(job, old)
        evidence.check(private)
        journals[path.name] = evidence.files[str(private)]['sha256']
    controls = list(v.controls(suite)) if journals else []
    count = matched = profiles = 0
    target = snapshot_file(suite, method)
    with ExitStack() as stack:
        stream = None
        for row, trace in records(folder, [identity, suite, method]):
            require(count < len(controls), 'Excess source rows')
            control = controls[count]
            require(isinstance(row['raw'], str) and v.sampling(row['sampling']) == control['baseline_sampling_identity']
                    and digest(row['sampling']) == trace['sampling_identity']
                    and len(trace['generated_token_ids']) == trace['output_text_tokens'],
                    'Invalid source sampling or response')
            v.validate_trace(method, trace, control, retention=p.arm(old, method)[1])
            count += 1
            if matched == len(selected) or selected[matched]['index'] != trace['source_index']:
                continue
            item = selected[matched]
            require(item['question_identity'] == trace['question_identity']
                    and current['video_prompt_hashes'][suite][matched] == old['video_prompt_hashes'][suite][count-1],
                    'Source question or prompt changed')
            if matched < 3 and not trace['fixed_output_profile_records']:
                profiles += 1
            mapped = dict(trace, index=matched, expansion_weight=item['expansion_weight'], reused_from_index=count-1)
            if stage is not None:
                if stream is None:
                    (stage/target).parent.mkdir(parents=True)
                    stream = stack.enter_context((stage/target).open('xb'))
                append_record(stream, [identity, suite, method], row, mapped)
            matched += 1
    require(not done or count == done['count'], 'Completed source is missing journal rows')
    saved = {r['index'] for r in manifest['selected'][:count]}
    expected = sum(x['index'] in saved for x in selected)
    require(matched == expected, 'Selected rows must be an ordered prefix')
    print(f'{suite:26} {method:16} saved {count:3}   reuse {matched:3}/{len(selected)}'
          f'   missing profiles {profiles}', flush=True)
    receipt = dict(count=matched, source_count=count, source_complete=bool(done), journals=journals,
                   missing_profiles=profiles)
    if stage is not None and matched:
        receipt['sha256'] = p.audit.sha(stage/target)
    return receipt


def collect(source, current, stage=None):
    evidence = p.audit.Evidence(p.audit.safe(source, 'full'))
    old = evidence.read('protocol.json')
    compatible(old, current, p.read(p.STATIC/'protocol.json'))
    gate = p.audit.Evidence(source).read('video_gate/report.json', old['video_gate_sha256'])
    v.validate_gate(old, gate)
    identity = digest(old)
    cells = {}
    total = reused = profiles = 0
    for suite, method in p.cells(current):
        result = collect_cell(evidence, old, identity, current, suite, method, stage)
        cells.setdefault(suite, {})[method] = result
        total += len(current['videos'][suite]['selected'])
        reused += result['count']
        profiles += result['missing_profiles']
    evidence.unchanged()
    print(f'Reuse {reused}/{total} scored answers. Remaining {total-reused}. '
          f'{profiles} reused inputs need separate profiles.')
    return dict(source_protocol_sha256=identity, source_gate_sha256=old['video_gate_sha256'],
                target_identity=digest(current), importer_sha256=p.audit.sha(Path(__file__)),
                source_maps=OLD_MAPS, count=reused, cells=cells)


def verify_snapshot(out, current):
    folder = p.audit.safe(out, 'reuse')
    evidence = p.audit.Evidence(folder)
    receipt = evidence.read('receipt.json')
    require(receipt['target_identity'] == digest(current)
            and receipt['importer_sha256'] == p.audit.sha(Path(__file__)) and receipt['source_maps'] == OLD_MAPS,
            'Staged answers belong to another protocol or importer')
    total = 0
    for suite, method in p.cells(current):
        info = receipt['cells'][suite][method]
        require(0 <= info['count'] <= len(current['videos'][suite]['selected']), 'Invalid import count')
        if info['count']:
            evidence.check(snapshot_file(suite, method), info['sha256'])
            total += info['count']
    require(total == receipt['count'] > 0, 'Empty or incomplete import')
    evidence.unchanged()
    return receipt


def imported_rows(out, frozen, suite, method):
    receipt = frozen['video_reuse']
    info = receipt['cells'][suite][method]
    if not info['count']:
        return []
    require(receipt['importer_sha256'] == p.audit.sha(Path(__file__)), 'Importer changed')
    file = p.audit.safe(out, Path('reuse')/snapshot_file(suite, method))
    require(p.audit.sha(file) == info['sha256']
            and list(file.parents[1].glob('attempt_*/private.jsonl')) == [file], 'Changed imported journal')
    rows = list(records(file.parents[1], [receipt['source_protocol_sha256'], suite, method]))
    require(len(rows) == info['count'], 'Incomplete import')
    return rows


def check_import(imported, index, row, trace):
    if index >= len(imported):
        require('reused_from_index' not in trace, 'Unexpected import')
        return
    original, scored = imported[index]
    extra = ('fixed_output_profile_seconds', 'fixed_output_profile_records') if (
        index < 3 and not scored['fixed_output_profile_records']) else ()
    require(row == original and all(trace[k] == value for k,value in scored.items() if k not in extra),
            'Reused answer or scored trace changed')


def run(apply=False):
    from evaluation.runners.run_postquant_images import prepare, pin
    outputs = p.EXP/'outputs'
    source = p.audit.safe(outputs, OLD)
    out = p.audit.safe(outputs, NEW)
    require((source/'full/protocol.json').is_file(), 'Original r010 protocol missing at ' + str(source/'full'))
    with ExitStack() as stack:
        lock = stack.enter_context(p.audit.safe(source, 'full/.matrix.lock').open('rb'))
        fcntl.flock(lock, fcntl.LOCK_SH | fcntl.LOCK_NB)
        if apply:
            full = p.audit.safe(out, 'full')
            full.mkdir(parents=True, exist_ok=True)
            target_lock = stack.enter_context(p.audit.safe(full, '.matrix.lock').open('a'))
            fcntl.flock(target_lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        require(not any((out/name).exists() for name in ('preflight','video_gate','reuse'))
                and not any(f.name != '.matrix.lock' for f in (out/'full').glob('*')),
                'The 50-question queue already has evidence. Preserve it and do not import over it.')
        current, _ = prepare(None, p.ORIGINAL, with_video=True, retention=.10, video_only=True, videommmu_50=True)
        if not apply:
            collect(source, current)
            print('Preview only. Use --apply before the first screen startup.')
            return
        with tempfile.TemporaryDirectory(dir=out, prefix='.import-') as tmp:
            stage = Path(tmp)/'reuse'
            stage.mkdir(mode=0o700)
            receipt = collect(source, current, stage)
            require(receipt['count'] > 0, 'No reusable answers found')
            pin(stage/'receipt.json', receipt)
            verify_snapshot(Path(tmp), current)
            require(not (out/'reuse').exists(), 'Import exists')
            stage.rename(out/'reuse')
            print('Verified private import ready for the normal launcher:', out/'reuse')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--apply', action='store_true', help='Stage private answers before the first screen startup')
    args = parser.parse_args()
    os.environ.update(CUDA_VISIBLE_DEVICES='', HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1')
    try:
        run(args.apply)
    except BlockingIOError:
        sys.exit('A queue is locked. Wait for all controllers and workers to exit. Keep the lock files.')
