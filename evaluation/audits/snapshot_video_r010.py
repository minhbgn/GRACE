"""Read-only interim diagnostic for the r010 video screen with Dynamic FastV deferred."""
import datetime as dt
import fcntl
import hashlib
from pathlib import Path
import sys
import tempfile

from evaluation.audits import export_postquant_images as joint, export_run_audit as audit
from evaluation.audits.export_postquant_static import curate, numeric_shards
from evaluation.protocols import postquant_images as p, postquant_videos as v
from evaluation.protocols.postquant_images import require
from evaluation.runners import evaluation_health, reuse_video_r010 as reuse


def scope(root, frozen):
    require(frozen.get('kind') == p.FOLLOWUP_CONTRACT and frozen.get('video_only') is True
            and frozen.get('videommmu_50') is True and frozen.get('retention') == .10
            and 'recovery' not in frozen, 'Expected the video-only r010 Video-MMMU 50 screen')
    included, deferred = [], []
    for suite, method in p.cells(frozen):
        folder = audit.safe(root, p.cell(suite, method, frozen))
        marker = audit.safe(folder, 'COMPLETE.json')
        if method == 'dynamic_fastv':
            require(not marker.exists() and not any(folder.glob('attempt_*')),
                    f'{suite}/dynamic_fastv already started. Review status before exporting.')
            deferred.append(dict(suite=suite, method=method, status='deferred',
                                 expected=len(frozen['videos'][suite]['selected'])))
        else:
            require(marker.is_file(), f'Incomplete {suite}/{method}')
            included.append((suite, method))
    require(len(included) == 25 and len(deferred) == 5, 'Unexpected r010 schedule')
    return included, deferred


def collect_cell(evidence, frozen, suite, method, save):
    root = evidence.root
    prefix = p.cell(suite, method, frozen)
    done = p.completion(root, frozen, suite, method, evidence)
    require(done and done['count'] == len(frozen['videos'][suite]['selected']),
            f'Incomplete {suite}/{method}')
    save(prefix/'completion.json', curate(done))
    attempt = prefix/audit.component(done['attempt'])
    job = evidence.read(attempt/'job.json')
    for path in sorted((root/prefix).glob('attempt_*')):
        rel = prefix/audit.component(path.name)
        if audit.safe(root, rel/'private.jsonl').exists():
            evidence.check(rel/'private.jsonl')
        for name in ('job.json', 'runtime.json', 'validated.json', 'exit.json', 'status.json'):
            if audit.safe(root, rel/name).is_file():
                dest = prefix if rel == attempt and name != 'status.json' else rel
                save(dest/name, curate(evidence.read(rel/name)))

    imported = reuse.imported_rows(root.parent, frozen, suite, method) if 'video_reuse' in frozen else []
    require(done.get('imported_rows', 0) == len(imported), 'Imported count mismatch')
    stream = joint.video_rows(root/prefix, root/attempt, job, done, save, prefix, imported)
    count = 0

    def checked():
        nonlocal count
        for record in stream:
            count += 1
            yield record

    for name, data in numeric_shards(checked(), str(prefix/'telemetry')):
        save(name, data)
    require(count == done['count'], 'Missing telemetry')
    return dict(suite=suite, method=method, model=job['model'], retention=job['retention'],
                status='complete', result=curate(done), imported_rows=len(imported),
                new_scored_generations=count-len(imported))


def collect(root, save):
    evidence = audit.Evidence(root)
    frozen = evidence.read('protocol.json')
    included, deferred = scope(root, frozen)
    _, previous, code = p.review(followup=True)
    require(frozen['controls_manifest_sha256'] == p.RECEIPTS[p.STATIC]
            and frozen['smoke_manifest_sha256'] == p.RECEIPTS[p.SMOKE]
            and all(frozen[k] == x for k, x in v.screen(previous).items()), 'Changed screen or controls')
    historical = joint.historical_joint(frozen)
    if 'video_reuse' in frozen:
        target = {k:x for k,x in frozen.items() if k not in ('video_reuse','video_gate_sha256')}
        require(reuse.verify_snapshot(root.parent, target) == frozen['video_reuse'], 'Import receipt changed')
    gate = audit.Evidence(audit.safe(root.parent, 'video_gate')).read('report.json', frozen['video_gate_sha256'])
    v.validate_gate(frozen, gate)
    save('video_gate.json', curate(gate))
    for subdir, report, key in [('w8', 'gate.json', 'w8_gate_sha256'),
                                ('features', 'feature_reduction_gate.json', 'historical_feature_gate_sha256')]:
        value = audit.Evidence(audit.safe(p.ORIGINAL, subdir)).read('report.json', frozen['policy'][key])
        require(value['status'] == 'passed' and audit.curate(value) == p.read(p.SMOKE/report),
                'Gate differs from the reviewed smoke')
        save('historical_' + report if subdir == 'features' else report, audit.curate(value))
    protocol = curate(frozen)
    protocol.pop('model_paths', None)
    protocol['policy'].update(methods=list(p.FOLLOWUP), baseline_model='released_bf16', reducer_model='qat_w8')
    save('protocol.json', protocol)
    dense = evidence.read('released_bf16/model_provenance.json')
    require(dense['files_sha256'] == frozen['bf16_identity'], 'BF16 receipt changed')
    save('released_bf16/model_provenance.json', curate(dense))
    for name in ['qat_w8/model_provenance.json', 'datasets/image_assets.json',
                 *[f'datasets/{suite}.json' for suite in p.COUNTS],
                 *[path.relative_to(root) for path in sorted((root/'sessions').glob('*.json'))]]:
        save(name, curate(evidence.read(name)))
    health = evaluation_health.snapshot(root)
    save('health.json', dict(observed_utc=health['snapshot_utc'], assessment=health['assessment'],
                             workers=len(health['workers']), unreadable=len(health['unreadable_status'])))
    rows = [collect_cell(evidence, frozen, s, m, save) for s, m in included]
    scored = sum(r['result']['count'] for r in rows)
    require(scored == 4250 and sum(d['expected'] for d in deferred) == 850, 'Unexpected request totals')
    summary = dict(kind='interim_diagnostic', final_audit=False, quality_pass=False, deployment_validated=False,
                   complete_cells=len(rows), planned_cells=30, scored_requests=scored, planned_requests=5100,
                   deferred=deferred, controls=p.STATIC.name, controls_manifest_sha256=p.RECEIPTS[p.STATIC],
                   historical_joint=historical.name, historical_joint_manifest_sha256=audit.sha(historical/'manifest.json'))
    save('comparison.json', dict(summary, rows=rows))
    current = code | v.sources()
    sources = {k:dict(expected_sha256=h, matches=current.get(k) == h)
               for k,h in (frozen['code'] | frozen['video_code']).items()}
    save('audit.json', dict(summary, checkout_at_export=audit.checkout_identity(p.ROOT),
         source_files_at_export=sources, completion_artifact_hashes_verified_on_export_machine=True,
         raw_predictions_included=False, original_model_and_dataset_bytes_rehashed=False,
         independent_rescoring_possible=False))
    evidence.unchanged()
    require(scope(root, frozen) == (included, deferred), 'Queue changed during export')
    return evidence.files


def snapshot():
    root = audit.safe(p.EXP/'outputs', reuse.NEW + '/full')
    parent = audit.safe(p.ROOT, 'reports/run_audits')
    stamp = dt.datetime.now(dt.timezone.utc).strftime('%Y%m%dT%H%M%S_%fZ')
    target = audit.safe(parent, f'INTERIM_{reuse.NEW}_{stamp}')
    with audit.safe(root, '.matrix.lock').open('rb') as lock, tempfile.TemporaryDirectory(dir=parent) as tmp:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        bundle = Path(tmp)/'bundle'
        files, total = {}, 0

        def save(name, value):
            nonlocal total
            data = value if isinstance(value, bytes) else audit.encode(value)
            total += len(data)
            require(len(data) <= audit.MAX_FILE and total <= joint.MAX_TOTAL, 'Snapshot size limit')
            path = audit.safe(bundle, name)
            path.parent.mkdir(parents=True, exist_ok=True)
            with path.open('xb') as stream:
                stream.write(data)
            files[str(name)] = dict(bytes=len(data), sha256=hashlib.sha256(data).hexdigest())

        verified = collect(root, save)
        save('README.md', b'# Interim r010 video screen\n\n25 of 30 cells verified. Dynamic FastV is deferred. '
             b'Only the 4,250 scored requests are included. The protocol retains the full plan. '
             b'Project Static 004 and Joint 003 onto the same questions before comparing. '
             b'Reused answers retain original timings. Device and host load can vary across sessions. '
             b'Local integrity verification cannot rescore predictions or certify a final result.\n')
        manifest = dict(schema=audit.SCHEMA, kind='interim_diagnostic', final_audit=False, created_utc=stamp,
                        exporter_sha256=audit.sha(Path(__file__)), files=files.copy(), original_files_verified=verified)
        save('manifest.json', manifest)
        audit.verify(bundle)
        require(not target.exists() and not target.is_symlink(), 'Destination exists')
        bundle.rename(target)
    print('Interim diagnostic verified. 25/30 jobs, 4250/5100 scored requests. Dynamic FastV deferred.')
    print('Manifest SHA256', audit.sha(target/'manifest.json'))
    print(target.relative_to(p.ROOT))
    return target


if __name__ == '__main__':
    if len(sys.argv) != 1:
        sys.exit('Run from GRACE with python -B -m evaluation.audits.snapshot_video_r010')
    try:
        snapshot()
    except BlockingIOError:
        sys.exit('Matrix busy. Wait for all controllers and workers to exit. Keep the lock file.')
