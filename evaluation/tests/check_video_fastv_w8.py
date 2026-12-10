#!/usr/bin/env python3
"""User-operated bounded CUDA video adapter gate; never benchmark acceptance."""
from contextlib import contextmanager
import json
from pathlib import Path
import statistics
import sys

if __package__ in (None, ''):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from evaluation.protocols.postquant_static import code_identity, digest, read


@contextmanager
def capture_logits(model):
    records = []
    handle = model.lm_head.register_forward_hook(lambda module, args, output: records.append(output.detach().cpu()))
    try:
        yield records
    finally:
        handle.remove()


def check_generated(a, b, logits_a, logits_b):
    import torch
    from evaluation.protocols.w8_parity_diagnostics import comparison_stats
    comparisons = [comparison_stats(x, y, rtol=.01, atol=.01) for x, y in zip(logits_a, logits_b)]
    return dict(greedy_exact=bool(torch.equal(a, b)), logits=comparisons,
        captured_logit_steps=dict(baseline=len(logits_a), fastv_r100=len(logits_b)),
        failed_logit_steps_1based=[i + 1 for i, row in enumerate(comparisons) if not row['passed']],
        passed=bool(torch.equal(a, b)) and len(logits_a) == len(logits_b) == 8 and all(x['passed'] for x in comparisons))


def check_small_references(model, inputs, features, native_video, path_outputs):
    import torch
    from evaluation.protocols.token_reduction_runtime import prepare_features
    from evaluation.protocols.fastv_runtime import final_query_scores, retained_indices
    from evaluation.protocols.video_fastv_contract import unpack_indices, pack_indices, REFERENCE_CONTRACT
    from evaluation.protocols.w8_parity_diagnostics import comparison_stats
    from evaluation.tests.video_fastv_checks import (
        full_prefix_reference, score_layer_inputs, reconstructed_prefix_reference, reference_selection,
    )
    result = dict(contract=REFERENCE_CONTRACT)
    streamed = model.model.get_video_features
    try:
        model.model.get_video_features = native_video
        device = model.model.get_input_embeddings().weight.device
        direct = dict(inputs, pixel_values_videos=inputs['pixel_values_videos'].to(device))
        expected = prepare_features(model, direct)
    finally:
        model.model.get_video_features = streamed
    actual = [*features[:3], *features[3]]
    reference = [x.detach().cpu() for x in [*expected[:3], *expected[3]]]
    del expected, direct
    feature_count = 3 + len(model.config.vision_config.deepstack_visual_indexes)
    result['feature_coverage'] = dict(actual=len(actual), expected=len(reference), required=feature_count,
        passed=len(actual) == len(reference) == feature_count)
    result['features'] = [comparison_stats(a, b, rtol=0 if a.dtype in (torch.bool, torch.long) else .01,
        atol=0 if a.dtype in (torch.bool, torch.long) else .01) for a, b in zip(actual, reference)]
    selected = unpack_indices(path_outputs['fastv_r050'][2]['selected_positions'])
    for path in ('baseline', 'fastv_r050'):
        tokens, logits, stats = path_outputs[path]
        reference = reconstructed_prefix_reference(model, features,
            indices=selected if path == 'fastv_r050' else None, score_layer=1, tokens=tokens[0, :7].tolist(),
            native_final_norm=path == 'baseline')
        if path == 'baseline':
            expected_ids = reference_selection(reference['scores'], features[2][0], .5)
            result['global_selected_ids_exact'] = selected == expected_ids
            result['reference_selected_positions'] = pack_indices(expected_ids, features[0].shape[1])
            result['selection_coverage'] = dict(actual=len(selected), expected=len(expected_ids),
                symmetric_difference=len(set(selected).symmetric_difference(expected_ids)),
                missing_text_tokens=len(set((~features[2][0]).nonzero().flatten().tolist()) - set(selected)))
        result[path + '_replay'] = [comparison_stats(a, b, rtol=.03, atol=.03)
            for a, b in zip(logits, reference['logits'], strict=True)]
        result[path + '_greedy_exact'] = len(reference['logits']) == 8 and all(
            int(value.argmax(-1)[0, 0]) == int(tokens[0, step]) for step, value in enumerate(reference['logits']))
        result[path + '_reference_execution'] = {k: v for k, v in reference.items() if k not in ('scores', 'logits')}
        del reference
    # Preserve cross-shape BF16 observations, but never confuse them with a
    # same-execution cache/selector oracle. New v2 proof above is mandatory.
    normalized, rope = score_layer_inputs(model, features, 1)
    scores = final_query_scores(model.model.language_model.layers[1].self_attn, normalized, rope).cpu()
    cross_ids = retained_indices(scores, features[2][0], .5).tolist()
    cross = dict(blocking=False, global_selected_ids_exact=selected == cross_ids,
        selection_symmetric_difference=len(set(selected).symmetric_difference(cross_ids)))
    for path in ('baseline', 'fastv_r050'):
        tokens, logits, stats = path_outputs[path]
        prefix, records = [], []
        for step in range(8):
            expected = full_prefix_reference(model, features,
                indices=selected if path == 'fastv_r050' else None, score_layer=1, tokens=prefix)
            records.append(comparison_stats(logits[step], expected.cpu(), rtol=.03, atol=.03))
            prefix.append(int(tokens[0, step]))
        cross[path + '_replay'] = records
    result['cross_shape_diagnostics'] = cross
    result['failure_summary'] = dict(feature_coverage=not result['feature_coverage']['passed'],
        feature_indices_0based=[i for i, row in enumerate(result['features']) if not row['passed']],
        global_selection=not result['global_selected_ids_exact'],
        **{path + '_greedy': not result[path + '_greedy_exact'] for path in ('baseline', 'fastv_r050')},
        **{path + '_steps_1based': [i + 1 for i, row in enumerate(result[path + '_replay']) if not row['passed']]
           for path in ('baseline', 'fastv_r050')})
    result['passed'] = not any(result['failure_summary'].values())
    return result


def validate_arithmetic(records, expected_names):
    failed = []
    if set(records) != set(expected_names) or len(expected_names) != 196:
        failed.append('Incomplete 196-module arithmetic coverage')
    shapes = set()
    for name, calls in records.items():
        rows = {r['input_shape'][-2] for r in calls}
        shapes.update(rows)
        if 1 not in rows or 512 not in rows or not any(1 < n < 512 for n in rows):
            failed.append(name + ': missing 512/ragged/decode shapes')
        if not all(r['weight_reconstruction']['passed'] and r['packed_vs_fp32']['passed'] for r in calls):
            failed.append(name + ': arithmetic mismatch')
    return dict(status='failed' if failed else 'passed', failures=failed,
        checked_modules=len(records), input_row_shapes=sorted(shapes), real_linear_checks=records)


def run(job_path):
    import time
    import torch
    from transformers import AutoProcessor, GenerationConfig
    from evaluation.paths import GRACE_ROOT as ROOT
    from evaluation.protocols.evaluation_progress import ProgressLog
    from evaluation.protocols.qat_w8_runtime import load_w8, validate_w8_gate, QATW8Linear
    from evaluation.protocols.video_fastv_runtime import VIDEO_CONTRACT, EXECUTION, unpack_indices
    from evaluation.protocols.video_fastv_contract import compare_environments, require_environment
    from evaluation.protocols.postquant_video_worker import configure_tasks, measured_once, streamed_vision
    from evaluation.protocols.video_memory_runtime import adaptive_video_inputs
    from evaluation.protocols.video_protocol import local_video
    from evaluation.protocols.w8_parity_diagnostics import audit_packed_linears
    from evaluation.runners.run_lmms_matrix import write

    job_path = Path(job_path)
    job, attempt = read(job_path), job_path.parent
    if code_identity(ROOT) != job['source_identity']:
        raise ValueError('Video gate sources changed')
    parent = read(job['parent_gate'])
    from evaluation.audits.export_run_audit import sha
    if sha(Path(job['parent_gate'])) != job['parent_gate_sha256']:
        raise ValueError('Parent W8 report bytes changed')
    validate_w8_gate(parent, job['model_path'], 'sdpa', 'packed', 1, allow_fp16=False)
    torch.set_grad_enabled(False)
    torch.manual_seed(42)
    lmms = configure_tasks()
    lmms.source_check()
    from evaluation.tests.check_fastv_w8 import environment
    report = dict(kind='bounded_w8_video_adapter_gate', contract=VIDEO_CONTRACT, status='failed',
        quality_status='not_evaluated', deployment_validated=False, precision_policy=parent['precision_policy'],
        parent_gate_sha256=job['parent_gate_sha256'], parent_source_identity=parent['source_identity'],
        model_identity=parent['model_identity'], source_identity=job['source_identity'],
        fixture_manifest_sha256=digest(job['fixtures']), execution=EXECUTION,
        fixtures=[], profile=[], checks={}, failure_stage='initialization')
    with ProgressLog(attempt, total=6, stage='video_gate') as progress:
        try:
            before_device = None
            if job.get('reserve_gpus'):
                from evaluation.protocols.gpu_reservation import await_gpu_handoff
                before_device = lambda: await_gpu_handoff(attempt, job['controller_pid'])
            model, audit = load_w8(job['model_path'], 'sdpa', packed=True, before_device=before_device, progress=progress)
            report['environment'] = environment()
            report['checks']['environment'] = compare_environments(report['environment'], parent['environment'])
            require_environment(report['environment'], parent['environment'])
            processor = AutoProcessor.from_pretrained(job['model_path'], local_files_only=True)
            processor.tokenizer.pad_token_id = processor.tokenizer.eos_token_id
            model.generation_config = GenerationConfig(do_sample=False, num_beams=1, use_cache=True,
                eos_token_id=processor.tokenizer.eos_token_id, pad_token_id=processor.tokenizer.pad_token_id)
            native_video = model.model.get_video_features
            limit = min(36 * 1024**3, int(.9 * torch.cuda.get_device_properties(0).total_memory))
            if any(f['projected_full_kv_bytes'] + 13 * 1024**3 > limit for f in job['fixtures']):
                raise ValueError('Conservative model/KV/workspace estimate exceeds GPU budget')
            profile_inputs = {}
            with streamed_vision(model), lmms.video_no_network():
                for ordinal, fixture in enumerate(job['fixtures']):
                    report['failure_stage'] = f'fixture_{ordinal}'
                    progress.event('preparing_fixture', index=ordinal, suite=fixture['suite'])
                    with local_video(fixture['row']['asset']) as path:
                        inputs, meta = adaptive_video_inputs(processor, fixture['row'], path,
                            job['policy'], 'baseline', 1., decoder_token_cap=131072)
                    if digest(meta) != fixture['sampling_identity']:
                        raise ValueError('Gate sampling/geometry changed after CPU preflight')
                    inputs = inputs.to('cuda:0')
                    if ordinal in (0, 2):
                        profile_inputs[ordinal] = inputs
                    outputs, captured = {}, []
                    fixture_result = dict(index=ordinal, suite=fixture['suite'],
                        question_identity=fixture['question_identity'], sampling_identity=fixture['sampling_identity'], paths={})
                    report['fixtures'].append(fixture_result)
                    for name, method, retention in [('baseline', 'baseline', 1.), ('fastv_r100', 'fastv', 1.), ('fastv_r050', 'fastv', .5)]:
                        progress.event('gate_generation', index=ordinal, path=name)
                        before = audit['fused_calls']
                        torch.cuda.reset_peak_memory_stats()
                        options = dict(fixed=True, retention=retention, memory_limit_bytes=limit,
                            capture_features=captured.append if ordinal == 0 and method == 'baseline' else None)
                        if ordinal == 0 and name == 'baseline':
                            sidecar = torch.load(Path(job['model_path']) / 'qat_quantized_weights.bin',
                                map_location='cpu', weights_only=True)
                            with audit_packed_linears(model, sidecar, progress) as arithmetic, capture_logits(model) as logits:
                                generated, stats = measured_once(model, inputs, method, 8, **options)
                            report['checks']['arithmetic_shapes'] = validate_arithmetic(arithmetic,
                                [n for n, m in model.named_modules() if isinstance(m, QATW8Linear)])
                            del sidecar
                            if report['checks']['arithmetic_shapes']['status'] != 'passed':
                                raise ValueError('New video-shape arithmetic check failed')
                        else:
                            with capture_logits(model) as logits:
                                generated, stats = measured_once(model, inputs, method, 8, **options)
                        packed_calls = audit['fused_calls'] - before
                        if packed_calls <= 0 or torch.cuda.max_memory_allocated() > limit:
                            raise ValueError('Missing packed calls or exceeded memory budget')
                        original = stats['original_input_visual_tokens']
                        kept = original if retention == 1 else max(1, round(original * retention))
                        expected = [original] * 28 if retention == 1 else [original] * 2 + [kept] * 26
                        if stats['decoder_layer_visual_tokens'] != expected or stats['output_text_tokens'] != 8:
                            raise ValueError('Video gate layer/generation budget mismatch')
                        if method == 'fastv':
                            if stats['selection_calls'] != int(retention < 1):
                                raise ValueError('Selection phase repeated or omitted')
                            if len(unpack_indices(stats['selected_visual_ids'])) != kept:
                                raise ValueError('Selected video ID receipt mismatch')
                        stats.update(fused_w8_calls=packed_calls,
                            peak_gpu_allocated_bytes=torch.cuda.max_memory_allocated(),
                            peak_gpu_reserved_bytes=torch.cuda.max_memory_reserved())
                        fixture_result['paths'][name] = stats
                        outputs[name] = generated.cpu(), logits, stats
                        write(attempt / 'report.json', report)
                    fixture_result['no_pruning'] = check_generated(outputs['baseline'][0], outputs['fastv_r100'][0],
                        outputs['baseline'][1], outputs['fastv_r100'][1])
                    if not fixture_result['no_pruning']['passed']:
                        check = fixture_result['no_pruning']
                        raise ValueError(f'Video full-retention native adapter mismatch: fixture={ordinal}, '
                            f"greedy_exact={check['greedy_exact']}, "
                            f"failed_logit_steps_1based={check['failed_logit_steps_1based']}, "
                            f"captured_logit_steps={check['captured_logit_steps']}; see report.json")
                    if ordinal == 0:
                        report['checks']['small_independent_reference'] = check_small_references(
                            model, inputs, captured[0], native_video, outputs)
                        if not report['checks']['small_independent_reference']['passed']:
                            raise ValueError('Video independent reference/selection/replay mismatch: ' +
                                json.dumps(report['checks']['small_independent_reference']['failure_summary'], sort_keys=True) +
                                '; see report.json for numerical comparisons')
                    del outputs, captured, inputs
                    progress.event('fixture_passed', completed=ordinal + 1)
                # Correctness completed before any uninstrumented profiling.
                report['failure_stage'] = 'profiling'
                for ordinal, inputs in profile_inputs.items():
                    values, warmups = dict(baseline=[], fastv=[]), {}
                    def profile_once(method):
                        before = audit['fused_calls']
                        torch.cuda.reset_peak_memory_stats()
                        _, stats = measured_once(model, inputs, method, 32, fixed=True, memory_limit_bytes=limit)
                        stats.update(fused_w8_calls=audit['fused_calls'] - before,
                            peak_gpu_allocated_bytes=torch.cuda.max_memory_allocated(),
                            peak_gpu_reserved_bytes=torch.cuda.max_memory_reserved())
                        if stats['fused_w8_calls'] <= 0 or stats['peak_gpu_allocated_bytes'] > limit:
                            raise ValueError('Video profile has missing packed calls or exceeds memory budget')
                        return stats
                    for method in ('baseline', 'fastv'):
                        warmups[method] = profile_once(method)
                    for repeat in range(3):
                        for method in (('baseline', 'fastv') if repeat % 2 == 0 else ('fastv', 'baseline')):
                            progress.event('profile_repeat', index=ordinal, method=method, repeat=repeat + 1)
                            stats = profile_once(method)
                            values[method].append(stats)
                    ratios = [a['model_seconds'] / b['model_seconds'] for a, b in zip(values['baseline'], values['fastv'])]
                    report['profile'].append(dict(fixture_index=ordinal, warmups=warmups, repeats=values, paired_speedups=ratios,
                        median_speedup=statistics.median(ratios), minimum_speedup=min(ratios), maximum_speedup=max(ratios)))
            report.update(status='passed', failure_stage=None, performance_status='measured_not_quality_validated')
            progress.event('video_gate_passed')
        except BaseException as error:
            report.update(error_type=type(error).__name__, error=str(error), status='failed')
            raise
        finally:
            write(attempt / 'report.json', report)
    return report


if __name__ == '__main__':
    run(sys.argv[1])
