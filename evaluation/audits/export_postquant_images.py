"""Image and joint image/video audit export. Private checkpoint and prediction files never leave the server."""
import datetime as dt
import gzip
import hashlib
import json
import math
from pathlib import Path
import tempfile

from evaluation.audits import export_run_audit as audit
from evaluation.audits.export_postquant_static import numeric_shards, curate
from evaluation.protocols import postquant_images as p, postquant_videos as v
from evaluation.workers.postquant_images import records

MAX_TOTAL = 512 * 1024**2


def traces(folder, attempt, job):
    """Reconcile each committed prediction with the final merged numeric stream."""
    binding = [job['protocol_identity'], job['suite'], job['method']]
    with (attempt / 'telemetry.jsonl').open() as stream:
        for index, (line, pair) in enumerate(zip(stream, records(folder, binding, job.get('prior')), strict=True)):
            _, t = pair
            actual = json.loads(line)
            p.require(all(t[k] == v for k, v in actual.items()), 'Checkpoint/telemetry drift')
            p.validate_job_trace(job, t, index)
            yield {k: v for k, v in t.items() if k in audit.TELEMETRY_FIELDS or
                   k in ('physical_gpu', 'gpu_uuid_sha256')}


def video_rows(folder, attempt, job, done, save, prefix, imported=()):
    binding = [job['protocol_identity'],job['suite'],job['method']]
    weighted = correct = 0
    with (attempt/'telemetry.jsonl').open() as stream, (attempt/'scoring_numeric.jsonl').open() as scores:
        for line,score,pair,control in zip(stream,scores,records(folder,binding,job.get('prior')),v.job_controls(job),strict=True):
            row,t = pair
            point = json.loads(score)
            p.require(t == json.loads(line) and v.sampling(row['sampling']) == t['baseline_sampling_identity']
                      and p.digest(row['sampling']) == t['sampling_identity']
                      and all(point[k] == t[k] for k in ('index','source_index','question_identity','expansion_weight'))
                      and point['correct'] in (0,1), 'Video checkpoint or scoring drift')
            v.validate_job_trace(job,t,control)
            if imported:
                from evaluation.runners.reuse_video_r010 import check_import
                check_import(imported, t['index'], row, t)
            t['correct'] = point['correct']
            weighted += t['expansion_weight']*t['correct']
            correct += t['correct']
            # A 256-decision selection history can exceed the decompressed shard bound.
            if len(t.get('selected_visual_ids_by_step',[])) > 64:
                history = t.pop('selected_visual_ids_by_step')
                name = str(prefix / f"selection-{t['index']:04d}")
                for file,data in numeric_shards((dict(index=t['index'],step=i,selected_visual_ids=h)
                                                for i,h in enumerate(history)),name):
                    save(file,data)
                t['selection_sidecar_steps'] = len(history)
            yield t
    estimates = done['population_estimates']
    p.require(math.isclose(100*correct/done['count'],done['score_percent'],abs_tol=.00051) and
              math.isclose(100*weighted/job['video_manifest']['population_count'],
                           estimates['weighted_estimated_accuracy_percent']), 'Weighted video result drift')


def historical_joint(frozen):
    joint = p.ROOT/'reports/run_audits/postquant_joint_003_20261217T030621_946564Z'
    p.require(audit.sha(joint/'manifest.json') == 'd176d8ae067cd0c2c28c69743fe945f5be524c3ef47939cdff072a6a3d755853',
              'Historical W8 r050 receipt changed')
    audit.verify(joint)
    prior = p.read(joint/'protocol.json')
    p.require(prior['model_identity'] == frozen['model_identity'], 'Historical W8 model changed')
    return joint


def screened_control(directory, manifest):
    """Project a verified historical cell onto the exact screening questions."""
    done = p.read(directory/'completion.json')
    p.require(done['population_estimates']['subset_identity'] == manifest['parent_subset_identity'],
              'Wrong historical screening parent')
    selected = iter(manifest['selected'])
    item = next(selected)
    correct = cutoffs = count = 0
    seconds = weighted = 0.
    for path in sorted(directory.glob('telemetry-*.jsonl.gz')):
        with gzip.open(path, 'rt') as stream:
            for line in stream:
                row = json.loads(line)
                p.require(row['index'] == count, 'Historical telemetry order changed')
                count += 1
                if item is None or row['source_index'] != item['index']:
                    continue
                p.require(row['question_identity'] == item['question_identity'] and row['correct'] in (0,1),
                          'Historical question mismatch')
                correct += row['correct']
                weighted += row['correct'] * item['expansion_weight']
                seconds += row['model_seconds']
                cutoffs += row['hit_token_cap']
                item = next(selected, None)
    p.require(item is None and count == done['count'], 'Missing historical screening rows')
    n = len(manifest['selected'])
    return dict(metric=done['metric'], count=n, output_cutoffs=cutoffs, score_percent=100*correct/n,
                telemetry=dict(model_seconds=dict(total=seconds)),
                population_estimates=dict(subset_identity=manifest['subset_identity'],
                    weighted_estimated_accuracy_percent=100*weighted/manifest['population_count']))


def export(root, original):
    frozen = p.read(root / 'protocol.json')
    followup = 'retention' in frozen
    expected = p.FOLLOWUP_CONTRACT if followup else v.CONTRACT if 'videos' in frozen else p.CONTRACT
    p.require(frozen['kind'] == expected, 'Wrong packet')
    if followup:
        joint = historical_joint(frozen)
    p.review()
    if frozen.get('videommmu_50'):
        previous_static = p.read(p.STATIC/'protocol.json')
        p.require(frozen.get('video_only') and followup and
                  all(frozen[k] == value for k,value in v.screen(previous_static).items()),
                  'Screening questions or prompt hashes changed')
    if 'video_reuse' in frozen:
        from evaluation.runners.reuse_video_r010 import verify_snapshot
        target = {k:x for k,x in frozen.items() if k not in ('video_reuse','video_gate_sha256')}
        p.require(verify_snapshot(root.parent,target) == frozen['video_reuse'], 'Import receipt changed')
    evidence = audit.Evidence(root)
    previous = None
    video_table = {}
    if 'recovery' in frozen:
        from evaluation.protocols import joint_recovery as recovery
        from evaluation.audits import joint_sensitivity
        previous = audit.Evidence(recovery.source_root(root))
        p.require(recovery.inventory(root, frozen, previous) == frozen['recovery'],
                  'Joint 002 recovery evidence changed since preparation')
        old = previous.read('protocol.json')
    stamp = dt.datetime.now(dt.timezone.utc).strftime('%Y%m%dT%H%M%S_%fZ')
    parent = p.ROOT / 'reports/run_audits'
    target = parent / (audit.component(root.parent.name) + '_' + stamp)
    receipts, rows, total = {}, [], 0
    with tempfile.TemporaryDirectory(dir=parent, prefix='.images-') as tmp:
        bundle = Path(tmp) / 'bundle'

        def save(name, value):
            nonlocal total
            name = str(name)
            data = value if isinstance(value, bytes) else audit.encode(value)
            total += len(data)
            p.require(len(data) <= audit.MAX_FILE and total <= MAX_TOTAL, 'Audit size limit')
            path = audit.safe(bundle, name)
            path.parent.mkdir(parents=True, exist_ok=True)
            with path.open('xb') as stream:
                stream.write(data)
            receipts[name] = dict(bytes=len(data), sha256=hashlib.sha256(data).hexdigest())

        if previous:
            save('joint_002/protocol.json', curate(old))
            old_gate = audit.Evidence(previous.root.parent / 'video_gate')
            save('joint_002/video_gate.json', curate(old_gate.read('report.json', old['video_gate_sha256'])))
            for path in sorted((previous.root / 'sessions').glob('*.json')):
                rel = path.relative_to(previous.root)
                save(Path('joint_002') / rel, audit.curate(previous.read(rel)))
        protocol = curate(evidence.read('protocol.json'))
        if 'videos' in frozen or followup:
            gate = audit.Evidence(root.parent/'video_gate').read('report.json',frozen['video_gate_sha256'])
            v.validate_gate(frozen,gate)
            save('video_gate.json',curate(gate))
        if followup:
            name = 'released_bf16/model_provenance.json'
            dense = evidence.read(name)
            p.require(dense['files_sha256'] == frozen['bf16_identity'], 'BF16 receipt changed')
            save(name, audit.curate(dense))
            protocol.pop('model_paths',None)
            protocol['policy'].update(baseline_model='released_bf16',reducer_model='qat_w8')
        protocol['policy']['methods'] = list(p.FOLLOWUP if followup else p.METHODS)
        save('protocol.json', protocol)
        for name in ['qat_w8/model_provenance.json', 'datasets/image_assets.json',
                     *['datasets/' + s + '.json' for s in p.COUNTS]]:
            save(name, audit.curate(evidence.read(name)))
        for path in sorted((root / 'sessions').glob('*.json')):
            save(path.relative_to(root), audit.curate(evidence.read(path.relative_to(root))))
        for name, report, key in [('w8', 'gate.json', 'w8_gate_sha256'),
                                  ('features', 'feature_reduction_gate.json', 'feature_reduction_gate_sha256')]:
            if followup and name == 'features':
                key = 'historical_feature_gate_sha256'
            tracker = audit.Evidence(original / name)
            value = tracker.read('report.json', frozen['policy'][key])
            p.require(value['status'] == 'passed' and audit.curate(value) == p.read(p.SMOKE / report),
                      'Gate differs from the reviewed smoke')
            save('historical_' + report if followup and name == 'features' else report, audit.curate(value))
        dense_results = {}
        for suite, method in p.cells(frozen):
            source = p.prior(frozen, suite, method)
            inherited = source and source['complete']
            tracker, protocol_used = (previous, old) if inherited else (evidence, frozen)
            if inherited:
                p.require(not (root / p.cell(suite, method)).exists(), 'Duplicate joint 003 cell')
            done = p.completion(tracker.root, protocol_used, suite, method, tracker)
            p.require(done, f'Incomplete {suite}/{method}')
            prefix = p.cell(suite, method, frozen)
            folder = tracker.root / prefix
            attempt = prefix / audit.component(done['attempt'])
            save(prefix / 'completion.json', audit.curate(done))
            for name in ['job.json', 'runtime.json', 'validated.json', 'exit.json']:
                save(prefix / name, audit.curate(tracker.read(attempt / name)))
            def save_attempts(origin, parent):
                for path in sorted((origin.root / prefix).glob('attempt_*')):
                    for name in ('job.json','exit.json','status.json','runtime.json'):
                        if origin is tracker and path == tracker.root / attempt and name != 'status.json':
                            continue
                        if (path / name).is_file():
                            rel = path.relative_to(origin.root) / name
                            save(parent / rel, audit.curate(origin.read(rel)))
                    private = path / 'private.jsonl'
                    if private.exists():
                        origin.check(private.relative_to(origin.root))
            save_attempts(tracker, Path())
            if previous and not inherited:
                save_attempts(previous, Path('joint_002'))
            job = tracker.read(attempt / 'job.json')
            count = 0

            def checked_rows():
                nonlocal count
                if suite in frozen.get('videos',{}):
                    reused = ()
                    if 'video_reuse' in frozen:
                        from evaluation.runners.reuse_video_r010 import imported_rows
                        reused = imported_rows(root.parent,frozen,suite,method)
                    for record in video_rows(folder,tracker.root/attempt,job,done,save,prefix,reused):
                        if previous:
                            joint_sensitivity.record(video_table, suite, method, record)
                        count += 1
                        yield record
                    return
                for record, control in zip(traces(folder, tracker.root / attempt, job), p.controls(suite), strict=True):
                    p.require(control == (count, record['original_input_visual_tokens'], record['input_text_tokens']),
                              'Control alignment mismatch')
                    count += 1
                    yield record

            for name, data in numeric_shards(checked_rows(), str(prefix / 'telemetry')):
                save(name, data)
            p.require(count == done['count'], 'Missing telemetry')
            item = dict(model=job['model'], suite=suite, method=method, retention=job['retention'],
                        status='complete', result=audit.curate(done), controls={})
            if 'video_reuse' in frozen:
                imported = frozen['video_reuse']['cells'][suite][method]['count']
                p.require(done.get('imported_rows',0) == imported, 'Imported count mismatch')
                item.update(imported_rows=imported, new_scored_generations=count-imported)
            references = {m:p.STATIC / p.cell(suite,m) for m in ('baseline','fastv')}
            if followup:
                references = {'qat_w8_r100':references['baseline']}
                if method == 'baseline':
                    dense_results[suite] = done
                else:
                    references['released_bf16_r100'] = None
                    reference_root = p.STATIC if method == 'fastv' else joint
                    references[method+'_r050'] = reference_root / p.cell(suite,method)
            for reference, directory in references.items():
                if directory is not None and frozen.get('videommmu_50') and suite in v.REDRAW:
                    other = screened_control(directory, frozen['videos'][suite])
                    p.require(done['population_estimates']['subset_identity'] ==
                              other['population_estimates']['subset_identity'], 'Screening control mismatch')
                else:
                    other = dense_results[suite] if directory is None else p.read(directory / 'completion.json')
                    p.require(done['sample_identity'] == other['sample_identity'], 'Control mismatch')
                p.require((done['metric'], count) == (other['metric'], other['count']), 'Control mismatch')
                item['controls'][reference] = dict(score_delta_pp=done['score_percent']-other['score_percent'],
                    control_cutoffs=other['output_cutoffs'], control_score_percent=other['score_percent'],
                    cross_run_model_time_ratio=other['telemetry']['model_seconds']['total'] /
                                               done['telemetry']['model_seconds']['total'])
                if suite in frozen.get('videos',{}):
                    key = 'weighted_estimated_accuracy_percent'
                    item['controls'][reference]['weighted_delta_pp'] = (
                        done['population_estimates'][key] - other['population_estimates'][key])
            if previous:
                saved = source['count'] if source else 0
                item.update(joint_002_questions=saved, joint_003_questions=count-saved)
            rows.append(item)
        if previous:
            save('sensitivity.json', joint_sensitivity.report(frozen, video_table))
            previous.unchanged()
            save('joint_002/verified_files.json', previous.files)
        save('comparison.json', dict(rows=rows, controls=p.STATIC.name, quality_pass=False,
             **(dict(historical_joint=joint.name, joint_manifest_sha256=audit.sha(joint/'manifest.json')) if followup else {}),
             timing_scope='W8 controls are historical. GPU identity, interruptions and concurrent host load may differ.'))
        save('audit.json', dict(complete_cells=len(rows), scored_requests=sum(r['result']['count'] for r in rows),
             controls_manifest_sha256=frozen['controls_manifest_sha256'], checkout_at_export=audit.checkout_identity(p.ROOT),
             source_files_at_export={name:dict(expected_sha256=v, matches=audit.sha(p.ROOT/name)==v)
                                     for name,v in (frozen['code'] | frozen.get('video_code',{})).items()},
             completion_artifact_hashes_verified_on_export_machine=True, raw_predictions_included=False,
             original_model_and_dataset_bytes_rehashed=False, independent_rescoring_possible=False,
             quality_pass=False, deployment_validated=False))
        save('README.md', b'# Post-quantization follow-up\n\nSee comparison.json and audit.json. '
             b'See comparison.json for archived controls. Inspect per-request GPU IDs, cutoffs and timing before interpretation. '
             b'Server-side completion hashes and local payload integrity are distinct checks.\n')
        manifest = audit.encode(dict(schema=audit.SCHEMA, created_utc=stamp, files=receipts,
            exporter_sha256=audit.sha(Path(__file__)), original_files_verified=evidence.files))
        p.require(len(manifest) <= audit.MAX_FILE and total+len(manifest) <= MAX_TOTAL, 'Manifest size limit')
        (bundle / 'manifest.json').write_bytes(manifest)
        evidence.unchanged()
        audit.verify(bundle)
        p.require(not target.exists(), 'Destination exists')
        bundle.rename(target)
    return target
