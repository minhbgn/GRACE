#!/usr/bin/env python3
"""Read-only, one-shot diagnostic of live joint 003 and its two predecessors.

Run from the GRACE root. This file can be copied to a separate directory on
the worker host. No matrix lock, inference, writes into outputs or rescoring.
"""
import argparse
import csv
import datetime as dt
import hashlib
import io
import itertools
import os
from pathlib import Path
import sys
import tempfile

if __package__ in (None, ''):
    sys.path.insert(0, str(Path.cwd()))

from evaluation.audits import export_postquant_images as joint, export_run_audit as audit
from evaluation.audits.export_postquant_static import curate, numeric_shards
from evaluation.protocols import joint_recovery as recovery, postquant_images as p, postquant_videos as v
from evaluation.protocols.postquant_images import require
from evaluation.runners import evaluation_health
from evaluation.workers.postquant_images import records


def now():
    return dt.datetime.now(dt.timezone.utc).isoformat()


def health(root):
    """Keep progress and counters, without worker paths, messages, hosts or PIDs."""
    report = evaluation_health.snapshot(root)
    workers = []
    for r in report['workers']:
        rel = Path(r['directory']).relative_to(root)
        if len(rel.parts) != 4 or rel.parts[0] != 'qat_w8':
            continue
        workers.append(dict(suite=rel.parts[1], cell=rel.parts[2], attempt=rel.name,
            **curate({k:r[k] for k in ('status','stage','completed','total','warnings','errors',
                'returncode','elapsed_seconds','heartbeat_age_seconds','progress_age_seconds') if k in r})))
    return dict(observed_utc=report['snapshot_utc'], unreadable=len(report['unreadable_status']), workers=workers)


def capture(folder):
    """Freeze byte boundaries. An append after this point belongs to a future snapshot."""
    cuts = []
    for path in sorted(folder.glob('attempt_*/private.jsonl')):
        path = audit.safe(folder, path.relative_to(folder))
        stat = path.stat()
        cuts.append((path, stat.st_dev, stat.st_ino, stat.st_size))
    return cuts


def prefix_hashes(cuts):
    result = {}
    for path, device, inode, limit in cuts:
        digest = hashlib.sha256()
        count = 0
        with path.open('rb') as stream:
            stat = os.fstat(stream.fileno())
            require((stat.st_dev,stat.st_ino) == (device,inode), 'Journal was replaced')
            remaining = limit
            while remaining:
                block = stream.read(min(remaining, 1024**2))
                require(block, 'Journal was truncated')
                count += block.count(b'\n')
                remaining -= len(block)
                digest.update(block)
        result[path.parent.name] = dict(bytes=limit, rows=count, sha256=digest.hexdigest())
    return result


def partial(folder, frozen, suite, method, prior, cuts, save, summary_only):
    """Read only checksummed, newline-terminated rows under their original identities."""
    hashes = prefix_hashes(cuts)
    n = (prior['count'] if prior else 0) + sum(x['rows'] for x in hashes.values())
    require(n <= (p.COUNTS | v.COUNTS)[suite], 'Excess prefix coverage')
    binding = [p.digest(frozen), suite, method]
    stream = records(folder, binding, prior)
    video = suite in frozen['videos']
    controls = v.controls(suite) if video else p.controls(suite)
    def rows():
        for (row, t), control in zip(itertools.islice(stream,n), itertools.islice(controls,n), strict=True):
            if video:
                require(v.sampling(row['sampling']) == t['baseline_sampling_identity']
                        and p.digest(row['sampling']) == t['sampling_identity'], 'Video sampling mismatch')
                v.validate_trace(method, t, control)
                t.pop('correct', None)
                if len(t.get('selected_visual_ids_by_step', [])) > 64:
                    history = t.pop('selected_visual_ids_by_step')
                    if not summary_only:
                        name = str(p.cell(suite,method) / f"selection-{t['index']:04d}")
                        for file,data in numeric_shards((dict(index=t['index'],step=i,selected_visual_ids=h)
                                                        for i,h in enumerate(history)),name):
                            save(file,data)
                    t['selection_sidecar_steps'] = len(history)
                yield t
            else:
                require(control == (t['index'], t['original_input_visual_tokens'], t['input_text_tokens']),
                        'Image prefix geometry mismatch')
                p.validate_trace(method,t,t['index'])
                yield {k:x for k,x in t.items() if k in audit.TELEMETRY_FIELDS or
                       k in ('physical_gpu','gpu_uuid_sha256')}
    count = 0
    def checked():
        nonlocal count
        for row in rows():
            count += 1
            yield row
    if summary_only:
        for _ in checked():
            pass
    else:
        for name,data in numeric_shards(checked(),str(p.cell(suite,method)/'unscored')):
            save(name,data)
    require(count == n and prefix_hashes(cuts) == hashes, 'Captured prefix changed or missing')
    return n, hashes


def summary(suite, method, source, target, saved, done, baseline, old_count=0):
    score = seconds = speedup = delta = None
    if done is not None:
        require(done['count'] == target and done['sample_identity'] == baseline['sample_identity']
                and done['metric'] == baseline['metric'], 'Static 004 population or metric mismatch')
        score = done['score_percent']
        seconds = done['telemetry']['model_seconds']['total']
        speedup = baseline['telemetry']['model_seconds']['total'] / seconds
        delta = score - baseline['score_percent']
    metrics = done['telemetry'] if done else {}
    return dict(suite=suite, method=method, origin=source, status='complete' if done else
                ('unscored' if saved else 'pending'), expected=target, saved=saved,
                scored=done['count'] if done else 0, reused_002=old_count,
                score_pct=score, delta_vs_r100_pp=delta,
                weighted_video_pct=(done or {}).get('population_estimates',{}).get('weighted_estimated_accuracy_percent'),
                model_seconds=seconds, speedup_vs_r100=speedup,
                time_saved_pct=100*(1-1/speedup) if speedup else None,
                retention=metrics.get('actual_retention'),
                peak_gpu_bytes=metrics.get('peak_gpu_allocated_bytes',{}).get('max'),
                output_cutoffs=(done or {}).get('output_cutoffs'))


def complete_rows(tracker, prefix, done, job, save):
    folder = tracker.root / prefix
    attempt = folder / done['attempt']
    if job['suite'] in v.COUNTS:
        yield from joint.video_rows(folder,attempt,job,done,save,prefix)
    else:
        for t, control in zip(joint.traces(folder,attempt,job),p.controls(job['suite']),strict=True):
            require(control == (t['index'],t['original_input_visual_tokens'],t['input_text_tokens']),
                    'Static image geometry mismatch')
            yield t


def collect(root, save, summary_only):
    current = audit.Evidence(root)
    previous = audit.Evidence(recovery.source_root(root))
    frozen, old = [tracker.read('protocol.json') for tracker in (current, previous)]
    require('recovery' in frozen and frozen['recovery']['protocol_identity'] == p.digest(old),
            'Expected joint 003 bound to joint 002')
    recovery.compatible(old, frozen)
    require(frozen['controls_manifest_sha256'] == p.RECEIPTS[p.STATIC]
            and frozen['smoke_manifest_sha256'] == p.RECEIPTS[p.SMOKE], 'Unexpected control identity')
    # Sample live cells before spending time validating immutable historical artifacts.
    cuts = {}
    started = now()
    for suite, method in p.cells(frozen):
        prior = p.prior(frozen,suite,method)
        folder = audit.safe(root,p.cell(suite,method))
        if prior and prior['complete']:
            require(not folder.exists(), 'Duplicate completed cell')
        elif not (folder/'COMPLETE.json').is_file():
            cuts[suite,method] = capture(folder)
    captured = now()
    for name, tracker, protocol in [('joint_002',previous,old), ('joint_003',current,frozen)]:
        gate = audit.Evidence(tracker.root.parent/'video_gate').read('report.json',protocol['video_gate_sha256'])
        v.validate_gate(protocol, gate)
        save(f'{name}/video_gate.json',curate(gate))
        save(f'{name}/protocol.json',curate(protocol))
        save(f'{name}/health.json',health(tracker.root))
        for path in sorted((tracker.root/'sessions').glob('*.json')):
            rel = path.relative_to(tracker.root)
            save(f'{name}/{rel}',curate(tracker.read(rel)))
    _, static, code = p.review()
    v.review(static)
    require(code == frozen['code'] and v.sources() == frozen['video_code'], 'Joint 003 source drift')
    require(frozen['videos'] == static['videos'], 'Video manifest mismatch')
    if not summary_only:
        print('Verifying joint 002 inventory and original journal coverage',flush=True)
        require(recovery.inventory(root,frozen,previous) == frozen['recovery'], 'Recovery inventory changed')
    for name in ['qat_w8/model_provenance.json','datasets/image_assets.json',
                 *['datasets/'+s+'.json' for s in p.COUNTS]]:
        save(name,curate(current.read(name)))
    for name in ('gate.json','feature_reduction_gate.json'):
        save(name,p.read(p.SMOKE/name))
    rows, live = [], {}
    for suite, target in (p.COUNTS | v.COUNTS).items():
        print('Reading',suite,flush=True)
        baseline = p.read(p.STATIC/p.cell(suite,'baseline')/'completion.json')
        for method in ('baseline','fastv'):
            done = p.read(p.STATIC/p.cell(suite,method)/'completion.json')
            rows.append(summary(suite,method,'static_004',target,target,done,baseline))
        for method in p.METHODS:
            prefix = p.cell(suite,method)
            prior = p.prior(frozen,suite,method)
            n_old = prior['count'] if prior else 0
            inherited = prior and prior['complete']
            origin = 'joint_002' if inherited else ('joint_002+003' if n_old else 'joint_003')
            if not summary_only:
                # Attempt metadata is immutable once published. Active status
                # and heartbeat are handled only by the health snapshot.
                for name, evidence in [('joint_002',previous),('joint_003',current)]:
                    for path in sorted((evidence.root/prefix).glob('attempt_*')):
                        attempt = prefix / audit.component(path.name)
                        for file in ('job.json','runtime.json','exit.json'):
                            if (suite,method) in cuts and evidence is current and file != 'job.json':
                                continue
                            if (path/file).is_file():
                                rel = attempt/file
                                save(f'{name}/{rel}',curate(evidence.read(rel)))
            if (suite,method) in cuts:
                n, hashes = partial(root/prefix,frozen,suite,method,prior,cuts[suite,method],save,summary_only)
                live[str(prefix)] = hashes
                rows.append(summary(suite,method,origin,target,n,None,baseline,n_old))
                continue
            tracker, protocol = (previous,old) if inherited else (current,frozen)
            done = p.completion(tracker.root,protocol,suite,method,tracker)
            require(done is not None, 'Completion disappeared')
            if inherited:
                require(tracker.files[str(prefix/'COMPLETE.json')]['sha256'] == prior['completion_sha256']
                        and n_old == done['count'], 'Changed inherited completion')
            rows.append(summary(suite,method,origin,target,done['count'],done,baseline,n_old))
            attempt = prefix / audit.component(done['attempt'])
            save(prefix/'completion.json',curate(done))
            job = tracker.read(attempt/'job.json')
            if not summary_only:
                save(prefix/'validated.json',curate(tracker.read(attempt/'validated.json')))
                stream = complete_rows(tracker,prefix,done,job,save)
                count = 0
                def checked_rows():
                    nonlocal count
                    for row in stream:
                        count += 1
                        yield row
                for file,data in numeric_shards(checked_rows(),str(prefix/'telemetry')):
                    save(file,data)
                require(count == done['count'], 'Missing completed telemetry')
    for name, tracker in [('joint_002',previous),('joint_003',current)]:
        tracker.unchanged()
        save(f'{name}/verified_files.json',tracker.files)
    save('live_prefixes.json',live)
    table = io.StringIO()
    writer = csv.DictWriter(table, fieldnames=list(rows[0]), lineterminator='\n')
    writer.writeheader()
    writer.writerows(rows)
    save('comparison.csv',table.getvalue().encode())
    report = dict(kind='interim_diagnostic', quality_pass=False, final_audit=False,
                  captured_from_utc=started, captured_to_utc=captured, summary_only=summary_only,
                  static_bundle=p.STATIC.name,static_manifest_sha256=p.RECEIPTS[p.STATIC],
                  cells=len(rows),completed_cells=sum(r['status']=='complete' for r in rows),
                  expected=sum(r['expected'] for r in rows),saved=sum(r['saved'] for r in rows),
                  scored=sum(r['scored'] for r in rows),rows=rows)
    report['joint_only'] = {k:sum(r[k] for r in rows if r['origin'] != 'static_004')
                            for k in ('expected','saved','scored')}
    save('comparison.json',report)
    return report


def snapshot(summary_only=False):
    root = audit.safe(p.EXP/'outputs','postquant_joint_003/full')
    parent = p.ROOT/'reports/run_audits'
    stamp = dt.datetime.now(dt.timezone.utc).strftime('%Y%m%dT%H%M%S_%fZ')
    target = parent / ('INTERIM_joint_003_' + stamp)
    files, total = {}, 0
    with tempfile.TemporaryDirectory(dir=parent,prefix='.snapshot-') as scratch:
        bundle = Path(scratch)/'bundle'
        def save(name, data):
            nonlocal total
            if not isinstance(data,bytes):
                data = audit.encode(data)
            total += len(data)
            require(len(data) <= audit.MAX_FILE and total <= joint.MAX_TOTAL, 'Snapshot size limit')
            path = audit.safe(bundle,name)
            path.parent.mkdir(parents=True,exist_ok=True)
            with path.open('xb') as stream:
                stream.write(data)
            files[str(name)] = dict(bytes=len(data),sha256=hashlib.sha256(data).hexdigest())
        result = collect(root,save,summary_only)
        save('README.md', b'# Interim W8 diagnostic\n\nUse comparison.csv with the verified Static 004 bundle. '
             b'Saved includes unscored journal rows. Blank metrics are unavailable. '
             b'Only completed cells have scores or speedups. Model time excludes loading, scoring and retries. '
             b'Cross-run device and host load can differ. Health observations are asynchronous. '
             b'This snapshot cannot resume inference or certify a final result.\n')
        manifest = audit.encode(dict(schema=audit.SCHEMA,kind='interim_diagnostic',created_utc=now(),
                                     exporter_sha256=audit.sha(Path(__file__)),files=files))
        require(len(manifest) <= audit.MAX_FILE and total+len(manifest) <= joint.MAX_TOTAL, 'Manifest size limit')
        (bundle/'manifest.json').write_bytes(manifest)
        audit.verify(bundle)
        require(not target.exists() and not target.is_symlink(), 'Destination exists')
        bundle.rename(target)
    print(f"Interim: {result['completed_cells']}/{result['cells']} cells complete, "
          f"{result['saved']} saved, {result['scored']}/{result['expected']} scored")
    for row in result['rows']:
        if row['status'] != 'complete':
            print(row['suite'],row['method'],row['status'],row['saved'],'of',row['expected'])
    print('Manifest SHA256',audit.sha(target/'manifest.json'))
    print(target.relative_to(p.ROOT))
    return target


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--summary-only',action='store_true',
                        help='Compact diagnostic without per-question telemetry or full journal reconciliation')
    snapshot(parser.parse_args().summary_only)
