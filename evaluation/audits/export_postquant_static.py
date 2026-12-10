#!/usr/bin/env python3
"""Curated full-static packet export, including failed gates and budget stops.

All numeric telemetry is retained in losslessly gzipped shards. Raw predictions,
prompts and token IDs remain on the asset machine. No staging/committing here.
"""
from __future__ import annotations

import argparse
import datetime as dt
import gzip
import hashlib
import json
import math
from pathlib import Path
import tempfile
import sys

if __package__ in (None, ''):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from evaluation.paths import GRACE_ROOT as ROOT
from evaluation.audits import export_run_audit as audit
from evaluation.protocols import postquant_static as protocol

SCHEMA = 'grace_postquant_static_audit_v1'
# The revised video sample can contain >20 MiB of selection bits alone.
# Keep bounded lossless evidence; historical exporters retain their 20 MiB cap.
MAX_TOTAL = 48 * 1024**2


def curate(value, key=''):
    if key in ('row', 'gold', 'options', 'raw') or key in audit.PRIVATE_FIELDS:
        return None
    if isinstance(value, dict) and value.get('encoding') == 'bitset_lsb0_base64_v1':
        from evaluation.protocols.video_fastv_contract import unpack_indices
        # Lazy import of torch is avoided for JSON-only transfer verification;
        # export runs on the asset machine in the validated environment.
        unpack_indices(value)
        return {k: value[k] for k in ('encoding', 'length', 'count', 'sha256', 'data')}
    if isinstance(value, dict):
        result = {}
        for name, child in value.items():
            if name.startswith(('/', '\\')):
                if isinstance(child, str) and audit.HEX.fullmatch(child):
                    result['path_sha256_' + hashlib.sha256(name.encode()).hexdigest()] = child
                continue
            item = curate(child, name)
            if item is not None:
                result[name] = item
        return result
    if isinstance(value, list):
        return [cleaned for child in value if (cleaned := curate(child, key)) is not None]
    if isinstance(value, str) and key in ('video_contract', 'run_contract', 'estimator', 'design', 'image_scope', 'video_scope', 'video_subset_mode', 'timing_protocol', 'stage', 'active_stage', 'error_type', 'failure_stage'):
        # Enumerations used by this version; arbitrary user prose still drops.
        if len(value) <= 128 and all(c.isalnum() or c in '_-. ' for c in value):
            return value
        return None
    return audit.curate(value, key)


def encode(value):
    return (json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + '\n').encode()


def numeric_shards(rows, prefix):
    """Bound decompressed shard size; never omit or truncate a telemetry row."""
    chunk, size, index = [], 0, 0
    for row in rows:
        record = (json.dumps(curate(row), sort_keys=True, allow_nan=False) + '\n').encode()
        if len(record) > audit.MAX_FILE:
            raise ValueError('One numeric telemetry row exceeds the 5 MiB shard limit')
        if chunk and size + len(record) > audit.MAX_FILE:
            yield f'{prefix}-{index:03d}.jsonl.gz', gzip.compress(b''.join(chunk), mtime=0)
            index, chunk, size = index + 1, [], 0
        chunk.append(record)
        size += len(record)
    if chunk:
        yield f'{prefix}-{index:03d}.jsonl.gz', gzip.compress(b''.join(chunk), mtime=0)


def export_packet(output, *, destination=None, max_total=MAX_TOTAL, repo=ROOT, gate=None):
    output, repo = Path(output).resolve(), Path(repo).resolve()
    run = output / 'full'
    evidence = audit.Evidence(run)
    frozen = evidence.read('protocol.json')
    if frozen.get('kind') != protocol.RUN_CONTRACT:
        raise ValueError('Unsupported full-static protocol')
    stamp = dt.datetime.now(dt.timezone.utc).strftime('%Y%m%dT%H%M%S_%fZ')
    destination = Path(destination) if destination else repo / 'reports/run_audits' / (output.name + '_' + stamp)
    if destination.exists() or destination.is_symlink() or not destination.resolve().is_relative_to(repo / 'reports/run_audits'):
        raise ValueError('Choose a fresh reports/run_audits destination')
    payloads = {'protocol.json': encode(curate(frozen))}
    payloads['model_provenance.json'] = encode(curate(evidence.read('qat_w8/model_provenance.json')))
    if (run / 'datasets/image_assets.json').is_file():
        payloads['datasets/image_assets.json'] = encode(curate(evidence.read('datasets/image_assets.json')))
    rows, complete, numeric_count, paired_inputs = [], 0, 0, {}
    for suite in frozen['suites']:
        payloads['datasets/' + suite + '.json'] = encode(curate(evidence.read('datasets/' + suite + '.json')))
        for method in ('baseline', 'fastv'):
            directory = run / protocol.cell_id(suite, method)
            if not (directory / 'COMPLETE.json').exists():
                rows.append(dict(suite=suite, method=method, status='failed_or_incomplete' if list(directory.glob('attempt_*')) else 'pending'))
                # Failure diagnostics expose stage/code/numeric progress, never
                # raw logs or exception strings that may contain private data.
                for attempt in sorted(directory.glob('attempt_*')):
                    for name in ('status.json', 'progress_summary.json', 'exit.json'):
                        if (attempt / name).is_file():
                            rel = str(attempt.relative_to(run) / name)
                            payloads[rel] = encode(curate(evidence.read(rel)))
                    if (attempt / 'telemetry.jsonl').is_file():
                        rel = attempt.relative_to(run) / 'telemetry.jsonl'
                        with evidence.check(rel).open() as stream:
                            partial = [json.loads(line) for line in stream if line.strip()]
                        payloads.update(numeric_shards(partial, str(attempt.relative_to(run) / 'telemetry')))
                        rows[-1]['available_numeric_records'] = len(partial)
                        rows[-1]['completion_validated'] = False
                continue
            done = protocol.check_cell(run, suite, method, frozen)
            complete += 1
            prefix = protocol.cell_id(suite, method)
            marker = evidence.read(prefix / 'COMPLETE.json')
            attempt = prefix / audit.component(marker['attempt'])
            for name, checksum in marker['sha256'].items():
                evidence.check(attempt / audit.component(name), checksum)
            telemetry_path = evidence.check(attempt / 'telemetry.jsonl')
            with telemetry_path.open() as stream:
                telemetry = [json.loads(line) for line in stream if line.strip()]
            if len(telemetry) != done['count'] or [r['index'] for r in telemetry] != list(range(len(telemetry))):
                raise ValueError('Export telemetry coverage mismatch')
            if suite in protocol.VIDEO_SUITES:
                protocol.numerical_video_check(evidence.read(attempt / 'job.json'), telemetry)
                with evidence.check(attempt / 'scoring_numeric.jsonl').open() as stream:
                    scoring = [json.loads(line) for line in stream if line.strip()]
                selected = frozen['videos'][suite]['selected']
                if len(scoring) != len(selected) or any(
                    r['index'] != i or r['source_index'] != item['index'] or
                    r['question_identity'] != item['question_identity'] or
                    r['expansion_weight'] != item['expansion_weight'] or not 0 <= r['correct'] <= 1
                    for i, (r, item) in enumerate(zip(scoring, selected))):
                    raise ValueError('Video numeric scoring identity/coverage mismatch')
                weighted = 100 * sum(r['expansion_weight'] * r['correct'] for r in scoring) / frozen['videos'][suite]['population_count']
                if not math.isclose(weighted, done['population_estimates']['weighted_estimated_accuracy_percent'], abs_tol=1e-9):
                    raise ValueError('Saved weighted score differs from numeric correctness')
                for metric in ('model_seconds', 'request_seconds'):
                    estimate = sum(item['expansion_weight'] * r[metric] for r, item in zip(telemetry, selected, strict=True))
                    if not math.isclose(estimate, done['population_estimates']['projected_' + metric], abs_tol=1e-6):
                        raise ValueError('Saved projected latency differs from numeric records')
                for row, score in zip(telemetry, scoring, strict=True):
                    row['correct'] = score['correct']
                identities = [(r['question_identity'], r['baseline_sampling_identity'], r['original_input_visual_tokens'],
                               r['input_text_tokens']) for r in telemetry]
                if suite in paired_inputs and paired_inputs[suite] != identities:
                    raise ValueError('Paired video question/prompt/geometry coverage differs')
                paired_inputs[suite] = identities
            else:
                from evaluation.protocols.image_pilot import validate_execution
                validate_execution(evidence.read(attempt / 'job.json'), telemetry)
            numeric_count += len(telemetry)
            payloads[str(prefix / 'completion.json')] = encode(curate(marker))
            for name in ('job.json', 'validated.json', 'runtime.json', 'exit.json', 'progress_summary.json'):
                if (run / attempt / name).exists():
                    payloads[str(prefix / name)] = encode(curate(evidence.read(attempt / name)))
            payloads.update(numeric_shards(telemetry, str(prefix / 'telemetry')))
            rows.append(dict(suite=suite, method=method, status='complete', count=done['count'],
                score_percent=done['score_percent'], output_cutoffs=done['output_cutoffs'],
                population_estimates=done.get('population_estimates'), telemetry=done['telemetry']))
    for suite in frozen['suites']:
        a = next(r for r in rows if r['suite'] == suite and r['method'] == 'baseline')
        b = next(r for r in rows if r['suite'] == suite and r['method'] == 'fastv')
        if a['status'] == b['status'] == 'complete':
            b.update(score_delta_pp=b['score_percent'] - a['score_percent'],
                actual_generation_speedup=a['telemetry']['model_seconds']['total'] / b['telemetry']['model_seconds']['total'])
            aa, bb = a['telemetry']['fixed_output_profile']['mean_seconds'], b['telemetry']['fixed_output_profile']['mean_seconds']
            b['fixed_output_speedup'] = aa / bb if aa and bb else None
            if suite in protocol.VIDEO_SUITES:
                ae, be = a['population_estimates'], b['population_estimates']
                b['weighted_score_delta_pp'] = be['weighted_estimated_accuracy_percent'] - ae['weighted_estimated_accuracy_percent']
                b['projected_model_speedup'] = ae['projected_model_seconds'] / be['projected_model_seconds']
                b['projected_request_speedup'] = ae['projected_request_seconds'] / be['projected_request_seconds']
    gate_tracker = audit.Evidence(output)
    parent_job = gate_tracker.read('preparation.json')['gate_job']
    parent_path = Path(gate or parent_job['parent_gate']).resolve()
    parent_tracker = audit.Evidence(parent_path.parent)
    if audit.sha(parent_tracker.check(parent_path.name)) != frozen['parent_gate_sha256']:
        raise ValueError('Parent W8 gate bytes changed')
    parent = parent_tracker.read(parent_path.name)
    if (parent.get('status') != 'passed' or parent.get('model_identity') != frozen['model_identity'] or
            parent.get('source_identity') != frozen['parent_source_identity']):
        raise ValueError('Referenced parent gate does not match the prepared model/sources')
    payloads['parent_gate.json'] = encode(curate(parent))
    gate_complete = (output / 'video_gate/COMPLETE.json').exists()
    for attempt in sorted((output / 'video_gate').glob('attempt_*')):
        for name in ('report.json', 'status.json', 'progress_summary.json', 'exit.json'):
            if (attempt / name).is_file():
                rel = str(attempt.relative_to(output) / name)
                payloads[rel] = encode(curate(gate_tracker.read(rel)))
    if gate_complete:
        marker = gate_tracker.read('video_gate/COMPLETE.json')
        for name, checksum in marker['sha256'].items():
            gate_tracker.check(Path('video_gate') / audit.component(marker['attempt']) / audit.component(name), checksum)
        payloads['video_gate/completion.json'] = encode(curate(marker))
        from evaluation.protocols.video_fastv_contract import validate_gate_report
        gate_report = gate_tracker.read(Path('video_gate') / audit.component(marker['attempt']) / 'report.json')
        if not {'job.json', 'report.json', 'exit.json'} <= marker['sha256'].keys():
            raise ValueError('Missing gate completion evidence')
        if gate_tracker.read(Path('video_gate') / marker['attempt'] / 'exit.json').get('returncode') != 0:
            raise ValueError('Video gate exited unsuccessfully')
        validate_gate_report(gate_report, frozen, parent_job['fixtures'], protocol.digest(parent_job['fixtures']))
        if any(gate_report.get('environment', {}).get(k) != parent['environment'][k]
               for k in ('gpu', 'capability', 'torch', 'cuda', 'transformers', 'triton')):
            raise ValueError('Video gate environment binding mismatch')
    actual_complete = complete == 2 * len(frozen['suites'])
    if actual_complete and any(s in protocol.VIDEO_SUITES for s in frozen['suites']) and not gate_complete:
        raise ValueError('Completed video matrix lacks its passed adapter gate')
    status = 'completed_matrix' if actual_complete else 'diagnostic_incomplete_packet'
    payloads['comparison.json'] = encode(curate(dict(kind=status, rows=rows, quality_pass=False,
        complete_cells=complete, total_cells=2 * len(frozen['suites']), numeric_request_records=numeric_count)))
    for name in ('budget_stop.json', 'failure.json'):
        if (output / name).is_file():
            payloads[name] = encode(curate(gate_tracker.read(name)))
    for path in sorted((output / 'controller_events').glob('*.json')):
        relative = path.relative_to(output)
        payloads[str(relative)] = encode(curate(gate_tracker.read(relative)))
    payloads['audit.json'] = encode(dict(schema=SCHEMA, status=status,
        complete_cells=complete, total_cells=2 * len(frozen['suites']), video_gate_completion_present=gate_complete,
        quality_pass=False, deployment_validated=False, raw_hashes_verified_on_export_machine=True,
        raw_predictions_included=False, independent_rescoring_possible=False,
        original_model_and_dataset_bytes_rehashed=False,
        source_files_at_export={name: dict(expected_sha256=checksum,
            current_sha256=audit.sha(repo / name) if (repo / name).is_file() else None,
            matches=(repo / name).is_file() and audit.sha(repo / name) == checksum)
            for name, checksum in frozen['source_identity'].items()}))
    payloads['README.md'] = (f'# Static W8/FastV packet: {status}\n\n'
        'Read audit.json, comparison.json, protocol.json and the video_gate report.\n'
        'Gzipped JSONL shards retain every curated numeric request record; selections are lossless bitsets.\n'
        'A diagnostic incomplete packet is not a completed matrix or passed benchmark.\n'
        'Raw server hashes were checked during export. Local verify checks transferred bytes only.\n'
        'Prompts, answers, predictions and generated token IDs remain server-side.\n'
        'Review confidentiality and redistribution before staging; nothing is staged or committed.\n').encode()
    for tracker in (evidence, gate_tracker, parent_tracker):
        tracker.unchanged()
    if any(len(value) > audit.MAX_FILE for value in payloads.values()) or sum(map(len, payloads.values())) > max_total:
        raise ValueError('Curated packet exceeds the reviewed file/total size limit; no truncation performed. Export again with an explicitly reviewed limit.')
    manifest = dict(schema=SCHEMA, status=status, original_files_verified=dict(evidence.files),
        packet_files_verified=gate_tracker.files, parent_gate_files_verified=parent_tracker.files,
        files={name: dict(bytes=len(data), sha256=hashlib.sha256(data).hexdigest()) for name, data in payloads.items()})
    if len(encode(manifest)) > audit.MAX_FILE or sum(map(len, payloads.values())) + len(encode(manifest)) > max_total:
        raise ValueError('Manifest-inclusive packet exceeds size limit; no truncation performed')
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=destination.parent, prefix='.postquant-export-') as temporary:
        temporary = Path(temporary)
        for name, data in payloads.items():
            path = temporary / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(data)
        (temporary / 'manifest.json').write_bytes(encode(manifest))
        verify_packet(temporary)
        if destination.exists() or destination.is_symlink():
            raise ValueError('Destination appeared during export; refusing overwrite')
        temporary.rename(destination)
    return destination


def verify_packet(bundle):
    bundle = Path(bundle).resolve()
    manifest = json.loads(audit.safe(bundle, 'manifest.json').read_text())
    if manifest.get('schema') != SCHEMA:
        raise ValueError('Unsupported full-static audit schema')
    actual = {str(p.relative_to(bundle)) for p in bundle.rglob('*') if p.is_file() or p.is_symlink()}
    if actual != set(manifest['files']) | {'manifest.json'}:
        raise ValueError('Missing/unexpected transferred packet payload')
    for name, receipt in manifest['files'].items():
        path = audit.safe(bundle, name)
        if path.stat().st_size != receipt['bytes'] or audit.sha(path) != receipt['sha256']:
            raise ValueError('Transferred packet integrity mismatch: ' + name)
    return len(manifest['files'])


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('action', choices=['export', 'verify'])
    p.add_argument('path', type=Path)
    p.add_argument('--max-total-mib', type=int, default=48)
    p.add_argument('--gate', type=Path, help='Original parent W8 gate if externally moved')
    args = p.parse_args()
    if not 1 <= args.max_total_mib <= 256:
        p.error('--max-total-mib must be in 1..256')
    if args.action == 'verify':
        print('Packet payloads verified:', verify_packet(args.path))
    else:
        print(export_packet(args.path, max_total=args.max_total_mib * 1024**2, gate=args.gate))


if __name__ == '__main__':
    main()
