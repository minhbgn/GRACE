#!/usr/bin/env python3
"""Export completed token-reduction matrices for offline review; stdlib only.

This is a read-only evidence collector, not a scorer or correctness gate. Raw
predictions are hashed on the asset machine but never copied into the bundle.
"""
from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import math
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[2]
SCHEMA = 'grace_run_audit_v1'
MAX_FILE = 5 * 1024 * 1024
MAX_TOTAL = 20 * 1024 * 1024
HEX = re.compile(r'[0-9a-f]{64}')
COMPONENT = re.compile(r'[A-Za-z0-9][A-Za-z0-9_.-]*')
# Numeric trees retain every per-call error statistic and cache/selection trace.
# Only these string-valued fields survive; arbitrary prose/paths are omitted.
TEXT_FIELDS = set('''status kind contract quality_status attention runtime dtype
 model_dtype synthetic_dtypes activation_dtype accumulation_dtype integer_storage
 scale_storage source_log_scale_dtype name pattern reference oracle backend
 method model suite metric primary_metric scorer sample_identity repository revision
 loading_format python torch transformers triton cuda gpu source_commit started_utc
 arithmetic_reference budget_rounding w8_gate_contract w8_runtime w8_quality_status
 generation weight_reconstruction student teacher evaluation_protocol actual_dtype
 expected_dtype torch_dtype model_type architectures identity_verification phase
 float32_matmul_precision attempt triton_version mode generation_mode dynamic_fastv_mode
 source_identity evaluation_population'''.split())
TEXT_FIELDS.add('cutoff_policy')
TEXT_FIELDS.update('method_variant pivot_feature duplication_feature priority_feature budget_rule reconstruction oracle_scope'.split())
PRIVATE_FIELDS = set('''prompt prompts input_ids generated_token_ids original_tokens
 static_tokens reduced_tokens reference_tokens native_tokens packed_tokens target
 targets resps responses prediction predictions answer answers text question
 conversations traceback error dirty_state path model_path image asset assets
 samples results actual_top_ids reference_top_ids actual_top_logits reference_top_logits'''.split())
TELEMETRY_FIELDS = set('''index original_input_visual_tokens input_visual_tokens
 input_text_tokens output_text_tokens vision_and_embedding_seconds reduction_seconds
 prefill_seconds decode_seconds decoder_seconds model_seconds selector_seconds
 selection_calls score_layer pruning_boundary budget_rounding retained_original_positions
 retained_original_visual_ids decoder_layer_visual_tokens cache_lengths_by_step
 final_kv_tokens_by_layer final_kv_bytes_by_layer final_kv_bytes final_kv_tokens
 prefill_token_layer_workload fixed_output_profile_seconds fixed_output_profile_tokens
 peak_gpu_allocated_bytes fused_int4_calls fused_w8_calls max_new_tokens actual_retention
 generation_mode prefix_evaluations prefix_tokens_by_step recomputed_prefix_tokens
 prefix_assembly_seconds retained_original_positions_by_step retained_original_visual_ids_by_step
 reentered_visual_tokens_by_step decoder_layer_visual_tokens_by_step decoder_layer_tokens_by_step
 decoder_token_layer_workload decode_recompute_token_layer_workload'''.split())
TELEMETRY_FIELDS.update('method_variant method_config selection_events decoder_layer_tokens'.split())


def sha(path):
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def safe(root, relative):
    """Reject traversal and symlink evidence rather than following aliases."""
    relative = Path(relative)
    if relative.is_absolute() or not relative.parts or any(p in ('.', '..') for p in relative.parts):
        raise ValueError(f'Unsafe relative path: {relative}')
    current = root
    for part in relative.parts:
        current = current / part
        if current.is_symlink():
            raise ValueError(f'Symlink evidence is unsupported: {relative}')
    return current


def component(value):
    if not isinstance(value, str) or not COMPONENT.fullmatch(value) or value in ('.', '..'):
        raise ValueError('Expected a simple model/suite/method/attempt/name component')
    return value


def resolve_run_folder(folder):
    """Accept a matrix itself or a runner output containing one smoke/full matrix."""
    folder = Path(folder).resolve()
    if not folder.is_dir():
        raise ValueError(f'Run folder does not exist: {folder}')
    # The static video packet also exports diagnostic evidence before a matrix
    # comparison exists. Historical matrices keep their original requirements.
    path = folder / 'protocol.json'
    if path.is_file() and json.loads(path.read_text()).get('kind') == 'postquant_static_w8_v1':
        return folder
    if (folder / 'protocol.json').is_file() and (folder / 'comparison.json').is_file():
        return folder
    candidates = sorted(child for child in folder.iterdir()
                        if (child.name == 'full' or child.name.startswith(('smoke_', 'pilot_')))
                        and (child / 'protocol.json').is_file()
                        and ((child / 'comparison.json').is_file() or
                             json.loads((child / 'protocol.json').read_text()).get('kind') == 'postquant_static_w8_v1'))
    if len(candidates) == 1:
        return candidates[0].resolve()
    if candidates:
        choices = ', '.join(child.name for child in candidates)
        raise ValueError(f'Multiple run matrices in {folder}: {choices}. Specify the smoke_N/full folder to export.')
    raise ValueError(f'No protocol.json/comparison.json matrix found in {folder} or its smoke_N/full children')


def find_gate(run, expected):
    """Find the original gate by bytes, within the enclosing outputs tree only."""
    if not isinstance(expected, str) or not HEX.fullmatch(expected):
        raise ValueError('Malformed W8 gate SHA256 in protocol')
    search_root = next((p for p in (run, *run.parents) if p.name == 'outputs'), run.parent)
    visited = reports = 0
    for directory, children, files in os.walk(search_root, followlinks=False):
        visited += 1
        if visited > 2000:
            raise ValueError('Gate search exceeds 2000 directories; provide --gate PATH to its original report.json')
        path = Path(directory)
        depth = len(path.relative_to(search_root).parts)
        children[:] = sorted(name for name in children
                             if depth < 6 and not name.startswith(('.', 'attempt_'))
                             and name not in ('cache', 'caches', 'models', 'data', 'datasets', 'assets')
                             and not (path / name).is_symlink())
        if 'report.json' not in files:
            continue
        reports += 1
        if reports > 1000:
            raise ValueError('Gate search exceeds 1000 reports; provide --gate PATH to its original report.json')
        candidate = path / 'report.json'
        if not candidate.is_symlink() and candidate.stat().st_size <= 32 * 1024 * 1024 and sha(candidate) == expected:
            return candidate
    raise ValueError(f'No gate matching protocol SHA256 found under {search_root}. If moved elsewhere, provide --gate PATH to the original report.json.')


def default_bundle_name(run):
    label = f'{run.parent.name}_{run.name}' if run.name == 'full' or run.name.startswith(('smoke_', 'pilot_')) else run.name
    label = re.sub(r'[^A-Za-z0-9_.-]+', '_', label).strip('._-')[:120] or 'run'
    stamp = dt.datetime.now(dt.timezone.utc).strftime('%Y%m%dT%H%M%S_%fZ')
    return f'{label}_{stamp}'


def curate(value, key=''):
    """Retain metrics/identities, drop free text and dataset/model contents.

    Field filtering reduces accidental disclosure; human review is still required.
    Unknown numeric fields survive so new metric schemas do not silently vanish.
    """
    if key in PRIVATE_FIELDS:
        return None
    if value is None or isinstance(value, (bool, int)):
        return value
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError('Nonfinite audit metric')
        return value
    if isinstance(value, str):
        return value if key in TEXT_FIELDS or HEX.fullmatch(value) else None
    if isinstance(value, list):
        return [c for v in value if (c := curate(v, key)) is not None]
    if isinstance(value, dict):
        if key == 'packages':
            return {k: v for k, v in value.items() if isinstance(v, str)
                    and re.fullmatch(r'[0-9][A-Za-z0-9.+_-]*', v)}
        result = {}
        for k, v in value.items():
            if k.startswith(('/', '\\')):
                # Annotation fingerprints use absolute filenames as keys. Keep
                # their hashes under opaque path IDs without exposing account paths.
                if isinstance(v, str) and HEX.fullmatch(v):
                    result['path_sha256_' + hashlib.sha256(k.encode()).hexdigest()] = v
                continue
            cleaned = curate(v, k)
            if cleaned is not None:
                result[k] = cleaned
        return result
    raise ValueError('Unsupported JSON value')


def encode(value):
    return (json.dumps(value, sort_keys=True, indent=2, allow_nan=False) + '\n').encode()


class Evidence:
    def __init__(self, root):
        self.root = root
        self.files = {}
        self.stats = {}

    def check(self, relative, expected=None):
        path = safe(self.root, relative)
        before = self.signature(path)
        actual = sha(path)
        after = self.signature(path)
        if before != after or (expected is not None and actual != expected):
            raise ValueError(f'Evidence changed or hash mismatch: {relative}')
        name = str(relative)
        if name in self.files and self.files[name]['sha256'] != actual:
            raise ValueError(f'Evidence changed during export: {relative}')
        self.files[name] = dict(sha256=actual, bytes=path.stat().st_size)
        self.stats[name] = after
        return path

    def read(self, relative, expected=None):
        path = self.check(relative, expected)
        if path.stat().st_size > 32 * 1024 * 1024:
            raise ValueError(f'Metadata exceeds 32 MiB input bound: {relative}')
        payload = path.read_bytes()
        if hashlib.sha256(payload).hexdigest() != self.files[str(relative)]['sha256']:
            raise ValueError(f'Evidence changed while reading: {relative}')
        return json.loads(payload)

    def unchanged(self):
        for name, stat in self.stats.items():
            if self.signature(safe(self.root, name)) != stat:
                raise ValueError(f'Evidence changed during export: {name}')

    @staticmethod
    def signature(path):
        stat = path.stat()
        return stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns


def telemetry_shards(prefix, rows):
    """Keep full traces, splitting at row boundaries for small Git files."""
    shards, data = {}, bytearray()
    for row in rows:
        line = (json.dumps(row, sort_keys=True, allow_nan=False) + '\n').encode()
        if data and len(data) + len(line) > 1024 * 1024:
            shards[f'{prefix}/telemetry-{len(shards):03d}.jsonl'] = bytes(data)
            data.clear()
        data.extend(line)
    shards[f'{prefix}/telemetry-{len(shards):03d}.jsonl'] = bytes(data)
    return shards


def progress_summary(path, count):
    """Extract timing/counts from pinned events, excluding host, PID and messages."""
    requests, completed, first, last = [], None, None, None
    warnings = errors = 0
    with path.open() as stream:
        for line in stream:
            if len(line) > 2 * 1024 * 1024:
                raise ValueError('Progress event exceeds 2 MiB input bound')
            event = json.loads(line)
            first = first or event.get('time_utc')
            last = event.get('time_utc')
            warnings = max(warnings, event.get('warnings', 0))
            errors = max(errors, event.get('errors', 0))
            if event.get('stage') == 'worker_complete':
                completed = event.get('elapsed_seconds')
            if event.get('stage') == 'request_complete':
                requests.append(curate({k: event[k] for k in (
                    'index', 'completed', 'request_seconds', 'elapsed_seconds',
                    'generated_tokens', 'input_visual_tokens') if k in event}))
    return dict(available=True, first_event_utc=first, last_event_utc=last,
                worker_elapsed_seconds=completed, warnings=warnings, errors=errors,
                requests=requests, request_coverage_complete=(
                    [r.get('completed') for r in requests] == list(range(1, count + 1))),
                timing_scope='Worker elapsed includes loading; request time includes fixed-output profiles. Controller preflight/queue excluded.')


def checkout_identity(repo):
    def git(*args):
        result = subprocess.run(['git', '-C', str(repo), *args], capture_output=True, text=True)
        return result.stdout.strip() if result.returncode == 0 else None
    status = git('status', '--porcelain')
    return dict(head=git('rev-parse', 'HEAD'), branch=git('branch', '--show-current'),
                dirty=bool(status) if status is not None else None,
                recorded_at='export time, not run time')


def export(run, output, gate=None, repo=ROOT, reduction_gate=None):
    run, output, repo = Path(run).resolve(), Path(output).absolute(), Path(repo).resolve()
    if output.exists() or output.is_symlink():
        raise ValueError('Output already exists; choose a fresh bundle name')
    if not output.resolve().is_relative_to(repo / 'reports' / 'run_audits'):
        raise ValueError('Output must be inside GRACE/reports/run_audits/')
    evidence = Evidence(run)
    protocol = evidence.read('protocol.json')
    comparison = evidence.read('comparison.json')
    policy = protocol['policy']
    rows = comparison['rows']
    if not rows or any(row['status'] != 'complete' for row in rows):
        raise ValueError('Only fully completed matrices are supported; preserve failures separately')
    payloads = {'protocol.json': encode(curate(protocol)),
                'comparison.json': encode(curate(comparison))}
    gate_evidence = None
    if policy.get('w8_gate_sha256'):
        if gate is None:
            raise ValueError('This run requires --gate pointing to its exact original report.json')
        gate = Path(gate).absolute()
        gate_tracker = Evidence(gate.parent)
        report = gate_tracker.read(gate.name, policy['w8_gate_sha256'])
        if report.get('status') != 'passed' or report.get('contract') != policy.get('w8_gate_contract'):
            raise ValueError('Referenced W8 gate is not passed or has the wrong contract')
        payloads['gate.json'] = encode(curate(report))
        gate_evidence = dict(original_sha256=policy['w8_gate_sha256'],
                             status=report['status'], contract=report['contract'])
    elif gate is not None:
        raise ValueError('Run does not reference a W8 gate; refusing to attach an unrelated gate')
    feature_gate_evidence = None
    if policy.get('feature_reduction_gate_sha256'):
        expected = policy['feature_reduction_gate_sha256']
        reduction_gate = Path(reduction_gate) if reduction_gate else find_gate(run, expected)
        report = Evidence(reduction_gate.parent).read(reduction_gate.name, expected)
        if (report.get('status') != 'passed' or report.get('contract') != 'qwen3vl_feature_reduction_v1'
                or report.get('w8_gate_sha256') != policy.get('w8_gate_sha256')):
            raise ValueError('Referenced feature reduction gate is not passed/matching')
        payloads['feature_reduction_gate.json'] = encode(curate(report))
        feature_gate_evidence = dict(original_sha256=expected, status=report['status'], contract=report['contract'])
    elif reduction_gate is not None:
        raise ValueError('Run does not reference a feature reduction gate')
    identities, seen, audits = {}, set(), []
    continuation = protocol.get('continuation')
    reused = {}
    if continuation is not None:
        if (continuation.get('kind') != 'static_fastv_pilot_continuation_v1' or
                continuation.get('cutoff_policy') != 'record_and_continue' or
                continuation.get('generation_unchanged') is not True or
                continuation.get('quality_pass') is not False):
            raise ValueError('Unsupported continuation/quality contract')
        for item in continuation['reused']:
            key = (item['model'], item['suite'], item['method'])
            if key in reused:
                raise ValueError('Duplicate reused configuration')
            reused[key] = item
    for row in rows:
        model, suite, method = (component(row[k]) for k in ('model', 'suite', 'method'))
        ratio = row['retention']
        if not isinstance(ratio, (float, int)) or not math.isfinite(ratio) or not 0 < ratio <= 1:
            raise ValueError('Invalid retention')
        config = Path(model) / suite / f'{method}_r{round(100 * ratio):03d}'
        if str(config) in seen:
            raise ValueError('Duplicate comparison configuration')
        seen.add(str(config))
        reused_item = reused.get((model, suite, method))
        done = evidence.read(config / 'COMPLETE.json', reused_item['marker_sha256'] if reused_item else None)
        if reused_item and (done['count'], done['output_cutoffs']) != (reused_item['count'], reused_item['output_cutoffs']):
            raise ValueError('Reused completion differs from continuation receipt')
        if done != row['result']:
            raise ValueError(f'Stale comparison versus COMPLETE.json: {config}')
        if type(done.get('count')) is not int or done['count'] <= 0 or not isinstance(done.get('sample_identity'), str) or not HEX.fullmatch(done['sample_identity']):
            raise ValueError(f'Invalid completed question count/identity: {config}')
        if policy.get('image_pilot'):
            subset = policy['image_pilot']['suites'][suite]
            if (done['count'], done['sample_identity']) != (subset['count'], subset['sample_identity']):
                raise ValueError('Pilot completion differs from frozen subset')
        attempt = config / component(done['attempt'])
        hashes = done['sha256']
        required = {'job.json', 'runtime.json', 'validated.json', 'telemetry.jsonl', 'exit.json', 'results.json'}
        if not required <= hashes.keys() or not hashes:
            raise ValueError(f'Completion lacks required artifact hashes: {config}')
        for name, digest in hashes.items():
            component(name)
            if not isinstance(digest, str) or not HEX.fullmatch(digest):
                raise ValueError('Malformed completion SHA256')
            evidence.check(attempt / name, digest)
        documents = {name: evidence.read(attempt / name, hashes[name])
                     for name in ('job.json', 'runtime.json', 'validated.json', 'exit.json')}
        validated = {k: v for k, v in done.items() if k not in ('attempt', 'sha256')}
        if documents['validated.json'] != validated or documents['exit.json'].get('returncode') != 0:
            raise ValueError(f'Completion/validation/exit inconsistency: {attempt}')
        job = documents['job.json']
        if any(job.get(k) != row[k] for k in ('model', 'suite', 'method', 'retention')) or job.get('policy') != policy or job.get('limit') != protocol.get('limit'):
            raise ValueError(f'Job does not match matrix protocol: {attempt}')
        identity_key = (model, suite)
        identity = (done['count'], done['sample_identity'])
        if identity_key in identities and identities[identity_key] != identity:
            raise ValueError('Paired rows have different populations')
        identities[identity_key] = identity
        telemetry = []
        with safe(run, attempt / 'telemetry.jsonl').open() as stream:
            for line in stream:
                if len(line) > 2 * 1024 * 1024:
                    raise ValueError('Telemetry row exceeds 2 MiB input bound')
                item = json.loads(line)
                if item.get('index') != len(telemetry):
                    raise ValueError('Telemetry has missing/duplicate/out-of-order indices')
                telemetry.append(curate({k: v for k, v in item.items() if k in TELEMETRY_FIELDS}))
        if len(telemetry) != done['count']:
            raise ValueError('Telemetry coverage mismatch')
        prefix = str(config)
        payloads[prefix + '/completion.json'] = encode(curate(done))
        for name, document in documents.items():
            payloads[prefix + '/' + name] = encode(curate(document))
        payloads.update(telemetry_shards(prefix, telemetry))
        progress = progress_summary(safe(run, attempt / 'events.jsonl'), done['count']) if 'events.jsonl' in hashes else dict(available=False)
        payloads[prefix + '/progress_summary.json'] = encode(progress)
        required_metrics = {'selector_seconds', 'selection_calls', 'retained_original_positions',
                            'retained_original_visual_ids', 'decoder_layer_visual_tokens',
                            'cache_lengths_by_step', 'final_kv_tokens_by_layer', 'final_kv_bytes_by_layer'}
        if method == 'dynamic_fastv':
            required_metrics |= {'generation_mode', 'prefix_evaluations', 'prefix_tokens_by_step',
                                 'retained_original_visual_ids_by_step', 'reentered_visual_tokens_by_step',
                                 'decoder_layer_tokens_by_step', 'decoder_token_layer_workload',
                                 'decode_recompute_token_layer_workload'}
        if method in ('dart', 'sparsevlm_fixed', 'sparsevlm'):
            required_metrics |= {'method_config', 'selection_events', 'decoder_layer_tokens', 'decoder_token_layer_workload'}
        missing = sorted({k for t in telemetry for k in required_metrics if k not in t}) if method in ('fastv', 'dynamic_fastv', 'dart', 'sparsevlm_fixed', 'sparsevlm') else []
        calls = [t.get('fused_w8_calls') for t in telemetry]
        audits.append(dict(configuration=prefix, questions=len(telemetry),
                          reused_from_source=reused_item is not None,
                          output_cutoffs=done.get('output_cutoffs'),
                          missing_fastv_fields=missing,
                          fused_w8_calls_per_question=calls,
                          packed_w8_calls_positive=all(type(n) in (int, float) and n > 0 for n in calls)
                          if policy.get('w8_runtime') == 'packed' else None))
    for model in sorted({row['model'] for row in rows}):
        path = Path(model) / 'model_provenance.json'
        payloads[str(path)] = encode(curate(evidence.read(path)))
    for suite in sorted({row['suite'] for row in rows}):
        path = Path('datasets') / (suite + '.json')
        payloads[str(path)] = encode(curate(evidence.read(path)))
    if (run / 'datasets/image_assets.json').exists():
        path = Path('datasets/image_assets.json')
        payloads[str(path)] = encode(curate(evidence.read(path)))
    if continuation is not None:
        actual_keys = {(row['model'], row['suite'], row['method']) for row in rows}
        if not reused.keys() <= actual_keys:
            raise ValueError('Continuation references a configuration absent from comparison')
        quality = evidence.read('quality_review.json')
        if (quality.get('execution_complete') is not True or quality.get('quality_pass') is not False or
                quality.get('human_review_required') is not True or len(quality['rows']) != len(rows)):
            raise ValueError('Continuation requires complete execution with explicit quality review')
        by_key = {(r['model'], r['suite'], r['method']): r for r in quality['rows']}
        if set(by_key) != actual_keys:
            raise ValueError('Quality review population differs from comparison')
        for row in rows:
            review = by_key[(row['model'], row['suite'], row['method'])]
            done = row['result']
            if (review['count'], review['output_cutoffs'], review['score_percent']) != (
                    done['count'], done['output_cutoffs'], done['score_percent']):
                raise ValueError('Quality review metrics differ from completion')
            if len(review['cutoffs']) != done['output_cutoffs']:
                raise ValueError('Quality review cutoff coverage differs')
        video = evidence.read('video_cpu_preparation.json')
        if video.get('video_gpu_ready') is not False or video.get('human_review_required') is not True:
            raise ValueError('CPU video preparation cannot authorize video GPU execution')
        payloads['quality_review.json'] = encode(curate(quality))
        payloads['video_cpu_preparation.json'] = encode(curate(video))
    code = {}
    for name, expected in protocol.get('code', {}).items():
        path = safe(repo, name)
        actual = sha(path) if path.is_file() else None
        code[name] = dict(expected_sha256=expected, current_sha256=actual, matches=actual == expected)
    summary = dict(schema=SCHEMA, rows=audits, gate=gate_evidence, feature_reduction_gate=feature_gate_evidence,
                   source_files_at_export=code, checkout_at_export=checkout_identity(repo),
                   completion_artifact_hashes_verified_on_export_machine=True,
                   original_model_and_dataset_bytes_rehashed=False,
                   raw_predictions_included=False, independent_rescoring_possible=False,
                   scope='Numerical/runtime audit; source metadata and server-side hash receipt. Not a new scientific gate.')
    if continuation is not None:
        summary.update(quality_review_required=True, quality_pass=False,
                       reused_cells=len(reused), new_cells=len(rows)-len(reused),
                       cutoff_policy='record_and_continue')
    payloads['audit.json'] = encode(summary)
    payloads['README.md'] = (
        '# Completed matrix audit bundle\n\n'
        'Start with audit.json, comparison.json, protocol.json and gate.json (if referenced).\n'
        'Each configuration includes completion, job, runtime, validated, exit and per-question telemetry.\n'
        'Continuation bundles also include quality_review.json and video_cpu_preparation.json; inspect these before expanding runs.\n'
        'JSON is curated: prompts, output token IDs, predictions and free text are omitted.\n'
        'All completion-listed raw files were hashed on the export machine; their bytes stay there.\n'
        'manifest.json separates original-file receipts from curated bundle hashes.\n'
        'Local verification checks bundle integrity, not the absent raw artifacts, assets or scoring.\n'
        'Model/data identities are recorded run metadata, not freshly rehashed weights/data.\n'
        'Missing metric fields and nonpositive packed-call evidence remain visible in audit.json.\n'
        'Review confidentiality/redistribution before staging; a size limit is not a privacy check.\n'
    ).encode()
    manifest = dict(schema=SCHEMA, created_utc=dt.datetime.now(dt.timezone.utc).isoformat(),
                    exporter_sha256=sha(Path(__file__)),
                    original_files_verified=evidence.files, gate=gate_evidence,
                    files={name: dict(sha256=hashlib.sha256(data).hexdigest(), bytes=len(data))
                           for name, data in payloads.items()})
    payloads['manifest.json'] = encode(manifest)
    if any(len(data) > MAX_FILE for data in payloads.values()) or sum(map(len, payloads.values())) > MAX_TOTAL:
        raise ValueError('Bundle exceeds 5 MiB/file or 20 MiB total; nothing exported. Review a narrower collection scope; do not truncate evidence or rerun inference to shrink it.')
    evidence.unchanged()
    if gate_evidence:
        gate_tracker.unchanged()
    output.parent.mkdir(parents=True, exist_ok=True)
    # Publish only after all evidence and bounds pass. No source mutations.
    with tempfile.TemporaryDirectory(prefix='.audit-', dir=output.parent) as temp:
        staging = Path(temp) / 'bundle'
        staging.mkdir()
        for name, data in payloads.items():
            path = staging / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(data)
        if output.exists() or output.is_symlink():
            raise ValueError('Output appeared during export; refusing to overwrite')
        staging.rename(output)
    return manifest


def verify(bundle):
    bundle = Path(bundle).resolve()
    manifest = json.loads(safe(bundle, 'manifest.json').read_text())
    if manifest.get('schema') == 'grace_postquant_static_audit_v1':
        from evaluation.audits.export_postquant_static import verify_packet
        return verify_packet(bundle)
    if manifest.get('schema') != SCHEMA:
        raise ValueError('Unsupported audit schema')
    expected = set(manifest['files']) | {'manifest.json'}
    actual = {str(p.relative_to(bundle)) for p in bundle.rglob('*') if p.is_file() or p.is_symlink()}
    if actual != expected:
        raise ValueError('Bundle has missing or unexpected files')
    for name, record in manifest['files'].items():
        path = safe(bundle, name)
        if path.stat().st_size != record['bytes'] or sha(path) != record['sha256']:
            raise ValueError(f'Bundle integrity mismatch: {name}')
    return len(manifest['files'])


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv and argv[0] not in ('export', 'verify', '-h', '--help'):
        argv.insert(0, 'export')
    parser = argparse.ArgumentParser(description=__doc__,
        epilog='Shortcut: python evaluation/audits/export_run_audit.py RUN_FOLDER (same as export RUN_FOLDER).')
    sub = parser.add_subparsers(dest='action', required=True)
    collect = sub.add_parser('export', help='Read an existing completed matrix; no model/GPU imports')
    collect.add_argument('run_folder', metavar='RUN_FOLDER', type=Path, nargs='?', help='Completed matrix, or output folder with one smoke_N/full child')
    collect.add_argument('--run', type=Path, help='Legacy alternative to positional RUN_FOLDER')
    collect.add_argument('--gate', type=Path, help='Optional override if the original W8 gate is outside the neighboring outputs tree')
    collect.add_argument('--reduction-gate', type=Path, help='Optional override for a moved supplemental DART/SparseVLM gate')
    collect.add_argument('--name', help='Optional reports/run_audits/NAME override; default is run name plus UTC timestamp')
    check = sub.add_parser('verify', help='Verify transferred bundle bytes without server assets')
    check.add_argument('bundle', type=Path)
    args = parser.parse_args(argv)
    try:
        if args.action == 'verify':
            print(f'Bundle integrity verified: {verify(args.bundle)} files; raw server artifacts not rechecked')
        else:
            if (args.run_folder is None) == (args.run is None):
                parser.error('Specify one run folder, as RUN_FOLDER or --run PATH')
            run = resolve_run_folder(args.run_folder or args.run)
            protocol = Evidence(run).read('protocol.json')
            if protocol.get('kind') == 'postquant_static_w8_v1':
                from evaluation.audits.export_postquant_static import export_packet
                destination = ROOT / 'reports/run_audits' / component(args.name or default_bundle_name(run))
                export_packet(run.parent, destination=destination, gate=args.gate, repo=ROOT)
                print(f'Exported and verified {verify(destination)} curated files to {destination}; review before staging')
                return
            expected = protocol['policy'].get('w8_gate_sha256')
            gate = args.gate or (find_gate(run, expected) if expected else None)
            output = ROOT / 'reports/run_audits' / component(args.name or default_bundle_name(run))
            export(run, output, gate, repo=ROOT, reduction_gate=args.reduction_gate)
            count = verify(output)
            print(f'Exported and verified {count} curated files to {output}; review before staging')
    except (OSError, ValueError, KeyError, TypeError) as error:
        parser.exit(1, f'Audit export/verification failed: {error}\n')


if __name__ == '__main__':
    main()
