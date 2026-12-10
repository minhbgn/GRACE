#!/usr/bin/env python3
"""Frozen full supported-image / representative-video static FastV packet."""
from contextlib import ExitStack
import argparse
import datetime as dt
import fcntl
import json
import math
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

if __package__ in (None, ''):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from evaluation.paths import GRACE_ROOT as ROOT
from evaluation.protocols import postquant_static as protocol
from evaluation.audits import export_run_audit as old_audit

DEFAULT = ROOT / 'experiments/qat_w8a16_fastv_576_seed42/postquant_static.json'


def controller_event(output, kind, record):
    stamp = dt.datetime.now(dt.timezone.utc).strftime('%Y%m%dT%H%M%S_%fZ')
    protocol.pin(output / 'controller_events' / f'{kind}_{stamp}.json', record)


def selected_suites(value):
    available = protocol.IMAGE_SUITES + protocol.VIDEO_SUITES
    result = value.split(',') if value else available
    if not result or len(set(result)) != len(result) or set(result) - set(available):
        raise ValueError('Choose unique suites from ' + ','.join(available))
    return result


def prepare(spec, suites, gate, original_only, gpu):
    """CPU-only asset/environment/provenance checks and immutable plan creation."""
    from transformers import AutoProcessor
    from evaluation.runners import run_token_reduction_matrix as matrix
    from evaluation.protocols.qat_w8_runtime import validate_w8_gate
    from evaluation.protocols.w8_gate_contract import precision_policy
    from evaluation.protocols.postquant_video_worker import resolved_rows, rendered_rows, configure_tasks, preflight_harness
    from evaluation.protocols.video_protocol import local_video, probe
    from evaluation.protocols.video_memory_runtime import adaptive_video_geometry
    from evaluation.protocols.video_fastv_runtime import EXECUTION

    if spec['kind'] != protocol.RUN_CONTRACT or spec['allow_fp16'] is not False:
        raise ValueError('This packet freezes BF16 static W8 execution')
    lmms = configure_tasks()
    lmms.source_check()
    exp = matrix.Experiment(ROOT / spec['experiment'])
    parent = protocol.read(gate)
    validate_w8_gate(parent, exp.paths['qat_w8'], 'sdpa', 'packed', 1, allow_fp16=False)
    provenance = exp.provenance('qat_w8')
    provenance['export_validation'] = exp.validate_export('qat_w8')
    returned = ROOT / spec['review_bundle']
    reviewed = protocol.read(returned / 'protocol.json')
    if lmms.environment() != reviewed['environment']:
        raise ValueError('Use the original pinned grace environment')
    videos = protocol.prepare_videos(ROOT, spec, original_only=original_only)
    blocked = [s for s in suites if s in videos and not videos[s]['ready_for_adapter_gated_measurement']]
    if blocked:
        raise ValueError('Video accuracy/time backtest blocks suites before GPU: ' + ','.join(blocked))
    images = protocol.full_image_manifests([s for s in suites if s in protocol.IMAGE_SUITES])
    policy = dict(reviewed['policy'], image_pilot=images,
        w8_gate_sha256=old_audit.sha(gate), w8_precision_policy=precision_policy(False),
        max_new_tokens=256, fastv_score_layer=1, attention='sdpa',
        profile_samples=3, profile_warmup=1, profile_repeats=3, profile_tokens=32,
        cutoff_policy='record_and_continue')
    policy.pop('pilot_cutoff_policy', None)
    data, prompts = {}, {}
    for suite in suites:
        if suite in protocol.IMAGE_SUITES:
            data[suite] = dict(source_count=images['suites'][suite]['source_count'],
                sample_identity=images['suites'][suite]['source_identity'], frozen_indices=images['suites'][suite])
        else:
            rows, info = resolved_rows(suite, videos[suite])
            rendered, docs = rendered_rows(suite, rows, policy)
            prompts[suite] = [protocol.digest(r['prompt']) for r in rendered]
            print('CPU harness request/scoring preflight', suite, len(rows), flush=True)
            data[suite] = dict(dataset=info, subset_identity=videos[suite]['subset_identity'],
                selected_asset_identity=protocol.digest([r['asset'] for r in rows]),
                harness_cpu_preflight=preflight_harness(suite, docs, prompts[suite], policy))
    fixtures = []
    if any(s in protocol.VIDEO_SUITES for s in suites):
        processor = AutoProcessor.from_pretrained(str(exp.paths['qat_w8']), local_files_only=True)
        model_config = protocol.read(exp.paths['qat_w8'] / 'config.json')['text_config']
        if (model_config['num_hidden_layers'], model_config['num_key_value_heads'], model_config['head_dim']) != (28, 8, 128):
            raise ValueError('Video gate expects the reviewed 28-layer model')
        receipt = protocol.read(ROOT / spec['review_receipt'])
        for item in receipt['proposed_adapter_fixtures']:
            source_rows, info = matrix.load_video(item['suite'], None)
            row = source_rows[item['index']]
            if protocol.digest(row['id']) != item['question_identity'] or protocol.digest(row['video_id']) != item['video_identity']:
                raise ValueError('Gate fixture identity differs from reviewed proposal')
            rendered, _ = rendered_rows(item['suite'], [row], policy)
            with local_video(row['asset']) as path:
                metadata = probe(path, dict(fps=policy['video_fps'], longest_side=0), processor)
                sampling, adaptation = adaptive_video_geometry(processor, rendered[0], metadata,
                    policy, 'baseline', 1., 131072)
            count = adaptation['adaptive_baseline_visual_tokens'] + adaptation['exact_text_tokens']
            if len(fixtures) == 0 and count % 512 in (0, 1):
                raise ValueError('Small fixture lacks a nontrivial ragged tail for the declared arithmetic coverage')
            fixtures.append(dict(item, row=rendered[0], sampling_identity=protocol.digest(sampling),
                decoder_input_tokens=count, projected_full_kv_bytes=(count + 255) * 28 * 4096,
                projected_half_kv_bytes=((count + 255) * 2 +
                    (adaptation['exact_text_tokens'] + round(adaptation['adaptive_baseline_visual_tokens'] * .5) + 255) * 26) * 4096))
    output = ROOT / spec['output']
    frozen = dict(kind=protocol.RUN_CONTRACT, schema=1, source_identity=protocol.code_identity(ROOT),
        parent_gate_sha256=old_audit.sha(gate), parent_source_identity=parent['source_identity'],
        model_identity=parent['model_identity'], policy=policy, execution=EXECUTION,
        environment=lmms.environment(), specification=spec, suites=suites,
        video_subset_mode='original' if original_only else 'prespecified_revision', videos=videos,
        video_prompt_hashes=prompts, gpu=gpu, quality_pass=False, deployment_validated=False)
    protocol.pin(output / 'full/protocol.json', frozen)
    protocol.pin(output / 'full/qat_w8/model_provenance.json', provenance)
    for suite, receipt in data.items():
        protocol.pin(output / 'full/datasets' / (suite + '.json'), receipt)
    protocol.pin(output / 'full/datasets/image_assets.json', matrix.dataset_fingerprint())
    gate_job = dict(run_contract=protocol.RUN_CONTRACT, source_identity=frozen['source_identity'],
        parent_gate=str(gate), parent_gate_sha256=frozen['parent_gate_sha256'],
        model_path=str(exp.paths['qat_w8']), policy=policy, fixtures=fixtures)
    # Paths to local assets stay in the ignored preparation file, never the curated bundle.
    protocol.pin(output / 'preparation.json', dict(gate_job=gate_job, protocol_identity=protocol.digest(frozen)))
    print('CPU PLAN', json.dumps(dict(image_scored_requests=images['max_scored_requests'],
        images={s: dict(questions=v['count'], excluded=v['excluded_rows']) for s, v in images['suites'].items()},
        video_scored_requests=2 * sum(len(videos[s]['selected']) for s in suites if s in protocol.VIDEO_SUITES)),
        sort_keys=True), flush=True)
    return output, frozen, exp


def bounded_worker(command, env, log, timeout, *, attempt=None, gpu=None, reservations=None):
    """Own process group only; terminate descendants on timeout/interrupt."""
    process = subprocess.Popen(command, env=env, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
    try:
        deadline = time.monotonic() + timeout
        while process.poll() is None:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise subprocess.TimeoutExpired(command, timeout)
            if reservations is not None and (attempt / 'GPU_READY').exists() and not (attempt / 'GPU_GO').exists():
                from evaluation.workers.video_runtime import ensure_gpu_idle
                reservations.release(gpu)
                ensure_gpu_idle(gpu)
                (attempt / 'GPU_GO').touch()
            time.sleep(min(.05, remaining))
        return process.returncode
    except BaseException:
        if process.poll() is None:
            os.killpg(process.pid, signal.SIGTERM)
        try:
            process.wait(timeout=30)
        except subprocess.TimeoutExpired:
            os.killpg(process.pid, signal.SIGKILL)
            process.wait()
        raise


def launch(job, directory, command_file, gpu, timeout):
    from evaluation.runners.run_lmms_matrix import write
    from evaluation.workers.video_runtime import ensure_gpu_idle
    ensure_gpu_idle(gpu)
    if list(directory.glob('attempt_*')):
        raise ValueError('Unfinished attempt requires review; no automatic retry: ' + str(directory))
    attempt = directory / dt.datetime.now(dt.timezone.utc).strftime('attempt_%Y%m%dT%H%M%S_%fZ')
    attempt.mkdir(parents=True)
    job = dict(job, gpu=gpu, reserve_gpus=True, controller_pid=os.getpid())
    write(attempt / 'job.json', job)
    env = {k: v for k, v in os.environ.items() if k not in ('RANK', 'LOCAL_RANK', 'WORLD_SIZE')}
    env.update(CUDA_DEVICE_ORDER='PCI_BUS_ID', CUDA_VISIBLE_DEVICES=gpu, HF_HUB_OFFLINE='1',
        TRANSFORMERS_OFFLINE='1', PYTHONUNBUFFERED='1', TOKENIZERS_PARALLELISM='false',
        PYTORCH_CUDA_ALLOC_CONF='expandable_segments:True',
        TRITON_CACHE_DIR=str(ROOT / 'experiments/qat_w8a16_fastv_576_seed42/outputs/cache/triton'))
    print('RUN', str(directory.relative_to(ROOT)), 'log=' + str(attempt / 'run.log'), flush=True)
    rc = None
    from evaluation.protocols.gpu_reservation import GPUReservations
    reservations = GPUReservations()
    deadline = time.monotonic() + timeout
    try:
        reservations.acquire(gpu)
        with (attempt / 'run.log').open('w') as log:
            rc = bounded_worker([sys.executable, '-u', str(command_file), str(attempt / 'job.json')], env, log,
                max(.01, deadline - time.monotonic()), attempt=attempt, gpu=gpu, reservations=reservations)
        if rc:
            raise RuntimeError('Worker failed: ' + str(attempt / 'run.log'))
    finally:
        reservations.close()
        write(attempt / 'exit.json', dict(returncode=rc, timed_out_or_interrupted=rc is None))
    return attempt


def checked_video_gate(output, frozen):
    path = output / 'video_gate/COMPLETE.json'
    if not path.exists():
        return None
    tracker = old_audit.Evidence(path.parent)
    marker = tracker.read('COMPLETE.json')
    if not {'job.json', 'report.json', 'exit.json'} <= marker['sha256'].keys():
        raise ValueError('Video gate completion lacks mandatory evidence')
    attempt = Path(old_audit.component(marker['attempt']))
    for name, checksum in marker['sha256'].items():
        tracker.check(attempt / old_audit.component(name), checksum)
    report = tracker.read(attempt / 'report.json')
    if tracker.read(attempt / 'exit.json').get('returncode') != 0:
        raise ValueError('Video gate worker did not exit successfully')
    parent = protocol.read(protocol.read(output / 'preparation.json')['gate_job']['parent_gate'])
    if any(report.get('environment', {}).get(name) != parent['environment'][name]
           for name in ('gpu', 'capability', 'torch', 'cuda', 'transformers', 'triton')):
        raise ValueError('Video gate device/runtime differs from its parent')
    expected_fixtures = protocol.read(output / 'preparation.json')['gate_job']['fixtures']
    from evaluation.protocols.video_fastv_contract import validate_gate_report
    validate_gate_report(report, frozen, expected_fixtures, protocol.digest(expected_fixtures))
    if (report['status'] != 'passed' or report['source_identity'] != frozen['source_identity'] or
            report['parent_gate_sha256'] != frozen['parent_gate_sha256'] or
            report['model_identity'] != frozen['model_identity'] or
            report['fixture_manifest_sha256'] != protocol.digest(expected_fixtures) or
            report['precision_policy'] != frozen['policy']['w8_precision_policy'] or
            report['quality_status'] != 'not_evaluated' or report['deployment_validated'] is not False):
        raise ValueError('Video gate differs from full-run contract')
    tracker.unchanged()
    return report


def gate_run(output, frozen, gpu, seconds):
    report = checked_video_gate(output, frozen)
    if report is not None:
        print('REUSE exact passed video gate', flush=True)
        return report
    if seconds <= 0:
        raise ValueError('Wall budget exhausted before video gate; no GPU worker started')
    preparation = protocol.read(output / 'preparation.json')
    attempt = launch(preparation['gate_job'], output / 'video_gate',
        ROOT / 'evaluation/tests/check_video_fastv_w8.py', gpu, min(7200, seconds))
    report = protocol.read(attempt / 'report.json')
    if report['status'] != 'passed':
        raise ValueError('Video adapter gate failed; no benchmark dispatch')
    protocol.pin(output / 'video_gate/COMPLETE.json', dict(attempt=attempt.name,
        sha256={p.name: old_audit.sha(p) for p in attempt.iterdir() if p.is_file() and p.name != 'run.log'}))
    return checked_video_gate(output, frozen)


def summary(output, frozen):
    from evaluation.runners.run_token_reduction_matrix import summary as original_summary
    folder = output / 'full'
    original_summary(folder, ['qat_w8'], frozen['suites'], [('baseline', 1.), ('fastv', .5)])
    comparison = protocol.read(folder / 'comparison.json')
    old_note = comparison['note']
    comparison['note'] = old_note.replace(
        ' Seeded single-image development subsets; these are not full benchmark scores or quality equivalence proof.',
        ' Images cover the full supported single-image population. Videos use frozen subsets; sample scores and weighted population estimates are distinct. Quality review remains pending.')
    video_lines = ['', 'Video population estimates use the frozen inclusion weights. Historical W4 backtests do not validate W8 population equivalence.', '',
        '| Suite | Method | Sample score % | Estimated population score % | Projected model hours | Projected request hours |',
        '| --- | --- | ---: | ---: | ---: | ---: |']
    for row in comparison['rows']:
        done = row['result']
        if done is not None and row['suite'] in protocol.VIDEO_SUITES:
            row['population_estimates'] = done['population_estimates']
            e = done['population_estimates']
            video_lines.append(f"| {row['suite']} | {row['method']} | {done['score_percent']:.3f} | "
                f"{e['weighted_estimated_accuracy_percent']:.3f} | {e['projected_model_seconds'] / 3600:.3f} | "
                f"{e['projected_request_seconds'] / 3600:.3f} |")
    comparison.update(run_contract=protocol.RUN_CONTRACT, quality_pass=False,
        image_scope='full_supported_single_image_population',
        video_scope='frozen_representative_subsets_with_historical_w4_backtests')
    from evaluation.runners.run_lmms_matrix import write
    write(folder / 'comparison.json', comparison)
    markdown = folder / 'comparison.md'
    markdown.write_text(markdown.read_text().replace(old_note, comparison['note']) + '\n'.join(video_lines) + '\n')
    return comparison


def run_cells(output, frozen, exp, gpu, deadline):
    from evaluation.runners.run_lmms_matrix import write
    folder = output / 'full'
    for suite in frozen['suites']:
        for method, ratio in [('baseline', 1.), ('fastv', .5)]:
            if protocol.check_cell(folder, suite, method, frozen) is not None:
                print('REUSE completed', suite, method, flush=True)
                continue
            remaining = deadline - time.monotonic()
            if suite in protocol.VIDEO_SUITES:
                # Conservative planning anchor only; no assumption that old W4
                # timing is a validated W8 projection. Never extend the budget.
                estimate = 1.5 * frozen['videos'][suite]['historical_w4_sample_model_seconds'] + 1800
            else:
                estimate = .5 * frozen['policy']['image_pilot']['suites'][suite]['count'] + 600
            if remaining < estimate:
                controller_event(output, 'budget_stop', dict(status='stopped_before_next_cell', suite=suite, method=method,
                    seconds_remaining=remaining, historical_planning_seconds=estimate, automatic_retry=False))
                summary(output, frozen)
                return False
            job = dict(run_contract=protocol.RUN_CONTRACT, protocol_identity=protocol.digest(frozen),
                source_identity=frozen['source_identity'], model='qat_w8', suite=suite, method=method, retention=ratio,
                model_path=str(exp.paths['qat_w8']), model_identity=frozen['model_identity'],
                parent_gate=protocol.read(output / 'preparation.json')['gate_job']['parent_gate'],
                parent_gate_sha256=frozen['parent_gate_sha256'],
                w8_runtime='packed', limit=None, policy=frozen['policy'])
            if suite in protocol.VIDEO_SUITES:
                job.update(video_manifest=frozen['videos'][suite], video_prompt_hashes=frozen['video_prompt_hashes'][suite])
            attempt = launch(job, folder / protocol.cell_id(suite, method), Path(__file__), gpu, remaining)
            done = protocol.read(attempt / 'validated.json')
            done.update(attempt=attempt.name, sha256={p.name: old_audit.sha(p) for p in attempt.iterdir()
                if p.is_file() and p.name != 'run.log'})
            protocol.pin(attempt.parent / 'COMPLETE.json', done)
            protocol.check_cell(folder, suite, method, frozen)
            summary(output, frozen)
    return True


def worker(job_path):
    from evaluation.protocols.evaluation_progress import ProgressLog
    job = protocol.read(job_path)
    if job.get('run_contract') != protocol.RUN_CONTRACT or job['source_identity'] != protocol.code_identity(ROOT):
        raise ValueError('Full-run worker source/contract mismatch')
    from evaluation.protocols.qat_w8_runtime import validate_w8_gate
    parent = protocol.read(job['parent_gate'])
    if old_audit.sha(Path(job['parent_gate'])) != job['parent_gate_sha256'] or parent['model_identity'] != job['model_identity']:
        raise ValueError('Full-run worker parent gate/model binding mismatch')
    validate_w8_gate(parent, job['model_path'], 'sdpa', 'packed', 1, allow_fp16=False)
    from evaluation.runners import run_token_reduction_matrix as matrix
    matrix.source_check()
    if job['suite'] in protocol.VIDEO_SUITES:
        from evaluation.protocols.postquant_video_worker import video_worker
        with ProgressLog(Path(job_path).parent, total=len(job['video_manifest']['selected']), suite=job['suite'], method=job['method']) as progress:
            video_worker(job_path, progress)
    else:
        from unittest.mock import patch
        original = matrix.image_validation
        def validate(*args, **kwargs):
            result = original(*args, **kwargs)
            result['scoring']['evaluation_population'] = 'full_supported_single_image_population'
            result['metric'] = result['metric'].replace('__single_image_pilot', '__single_image_population').replace('_single_image_pilot', '_single_image_population')
            result['scoring']['primary_metric'] = result['metric']
            result['quality_pass'] = False
            return result
        with patch.object(matrix, 'image_validation', validate):
            matrix.worker(job_path)


def main(argv=None):
    started = time.monotonic()
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('action', choices=['plan', 'check', 'gate', 'run', 'export'], nargs='?', default='plan')
    p.add_argument('--spec', type=Path, default=DEFAULT)
    p.add_argument('--gpu', default='0')
    p.add_argument('--gate', type=Path, help='Exact original passed W8 report, if moved')
    p.add_argument('--suites')
    p.add_argument('--video-subsets', choices=['original', 'revised'], default='original',
        help='Revised explicitly selects the larger prespecified CPU-backtested populations')
    p.add_argument('--budget-hours', type=float, help='Explicit user-operated run wall budget; required for run')
    args = p.parse_args(argv)
    if not args.gpu.isdigit():
        p.error('--gpu must be one physical nonnegative GPU index')
    if args.action == 'run' and (args.budget_hours is None or not math.isfinite(args.budget_hours) or args.budget_hours <= 0):
        p.error('run requires a finite positive --budget-hours; no implicit multi-day GPU budget')
    spec, suites = protocol.read(args.spec), selected_suites(args.suites)
    if args.action == 'plan':
        videos = protocol.prepare_videos(ROOT, spec, original_only=args.video_subsets == 'original')
        print(json.dumps(dict(kind=spec['kind'], suites=suites, methods=spec['methods'],
            image_scope=spec['image_population'], video_subset_mode=args.video_subsets,
            video=[dict(suite=s, questions=len(v['selected']), historical_w4_backtest_passed=v['backtest']['passed'],
                historical_w4_sample_hours=v['historical_w4_sample_model_seconds'] / 3600) for s, v in videos.items()],
            historical_paired_video_model_hours=2 * sum(v['historical_w4_sample_model_seconds'] for s, v in videos.items() if s in suites) / 3600,
            budget_hours=args.budget_hours, gpu_execution=False), indent=2))
        return
    output = ROOT / spec['output']
    if args.action == 'export':
        from evaluation.audits.export_postquant_static import export_packet
        print(export_packet(output, gate=args.gate))
        return
    parent_hash = protocol.read(ROOT / spec['review_bundle'] / 'audit.json')['gate']['original_sha256']
    gate = args.gate or old_audit.find_gate(ROOT / spec['output'], parent_hash)
    if old_audit.sha(gate) != parent_hash:
        raise ValueError('Parent W8 gate is not the exact reviewed report')
    output.mkdir(parents=True, exist_ok=True)
    with (output / '.packet.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        output, frozen, exp = prepare(spec, suites, gate, args.video_subsets == 'original', args.gpu)
        if args.action == 'check':
            print('CPU preflight passed; no CUDA inference executed')
            return
        from evaluation.workers.video_runtime import gpu_lock, ensure_gpu_idle
        try:
            with gpu_lock(args.gpu):
                ensure_gpu_idle(args.gpu)
                deadline = started + (7200 if args.action == 'gate' else args.budget_hours * 3600)
                if any(s in protocol.VIDEO_SUITES for s in suites):
                    report = gate_run(output, frozen, args.gpu, deadline - time.monotonic())
                    medium = next(row for row in report['profile'] if row['fixture_index'] == 2)
                    if args.action == 'run' and (medium['median_speedup'] <= 1 or medium['minimum_speedup'] <= 1):
                        raise ValueError('Medium video profiling has no stable speedup; full dispatch requires result review')
                if args.action == 'run':
                    completed = run_cells(output, frozen, exp, args.gpu, deadline)
                    if not completed:
                        print('Stopped before next cell to respect budget. Completed cells will be verified/reused on manual resume.')
        except BaseException as error:
            from evaluation.runners.run_lmms_matrix import write
            controller_event(output, 'failure', dict(status='failed_or_interrupted', error_type=type(error).__name__,
                error=str(error), automatic_retry=False))
            raise
        finally:
            from evaluation.audits.export_postquant_static import export_packet
            try:
                print('RETURN THIS ENTIRE BUNDLE:', export_packet(output))
            except Exception as error:
                print('Packet collection failed; raw evidence retained. Re-export without inference:', type(error).__name__, str(error), file=sys.stderr)


if __name__ == '__main__':
    if len(sys.argv) == 2 and sys.argv[1].endswith('/job.json'):
        worker(sys.argv[1])
    else:
        main()
