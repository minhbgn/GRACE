"""Portable video execution/selection receipt contract; no tensor imports."""
import base64
import hashlib
import math
import statistics


VIDEO_CONTRACT = 'qwen3vl_global_static_fastv_video_v1'
REFERENCE_CONTRACT = 'qwen3vl_video_shape_matched_prefix_reconstruction_v2'
EXECUTION = dict(vision_temporal_group_chunk=1, prefill_chunk_tokens=512,
    adaptive_baseline_decoder_tokens=131072, output_reserve=256,
    adaptation='shared per-clip spatial baseline; preserve full duration and 2 fps',
    video_pixels='CPU, staged per vision chunk', decoder_features='CPU, staged per prefill chunk',
    cache='full GPU KV; no eviction', timing_protocol='global_static_video_v1')


ENVIRONMENT_FIELDS = ('gpu', 'capability', 'torch', 'cuda', 'transformers', 'triton')


def compare_environments(actual, expected):
    """Compare live and saved identities, normalizing only capability tuple/list.

    torch.cuda.get_device_capability returns a tuple; JSON preserves its values
    as a list. Versions/device names remain exact, and malformed/missing fields
    are rejected even when both sides contain the same malformed value.
    """
    def canonical(environment):
        values = {name: environment.get(name) for name in ENVIRONMENT_FIELDS}
        capability = values['capability']
        valid = isinstance(capability, (tuple, list)) and len(capability) == 2 and all(
            type(part) is int and part >= 0 for part in capability)
        if valid:
            values['capability'] = list(capability)
        return values, valid
    live, live_capability_valid = canonical(actual)
    saved, saved_capability_valid = canonical(expected)
    matches = {name: (live[name] == saved[name] and
        (live_capability_valid and saved_capability_valid if name == 'capability' else
         isinstance(live[name], str) and bool(live[name]) and isinstance(saved[name], str)))
        for name in ENVIRONMENT_FIELDS}
    return dict(status='passed' if all(matches.values()) else 'failed',
                expected=saved, actual=live, matches=matches)


def require_environment(actual, expected):
    comparison = compare_environments(actual, expected)
    if comparison['status'] != 'passed':
        details = '; '.join(f"{name}: expected={comparison['expected'][name]!r}, actual={comparison['actual'][name]!r}"
            for name, matches in comparison['matches'].items() if not matches)
        raise ValueError('Video gate device/runtime differs from parent: ' + details)
    return comparison


def pack_indices(indices, length):
    """Lossless numeric selection receipt, bounded by one bit per position."""
    values = indices.tolist() if hasattr(indices, 'tolist') else list(indices)
    if type(length) is not int or length < 1 or values != sorted(set(values)) or any(
            type(i) is not int or not 0 <= i < length for i in values):
        raise ValueError('Invalid ordered selection')
    data = bytearray((length + 7) // 8)
    for i in values:
        data[i // 8] |= 1 << (i % 8)
    return dict(encoding='bitset_lsb0_base64_v1', length=length, count=len(values),
                sha256=hashlib.sha256(data).hexdigest(), data=base64.b64encode(data).decode())


def unpack_indices(receipt):
    if receipt.get('encoding') != 'bitset_lsb0_base64_v1':
        raise ValueError('Unknown selection encoding')
    n = receipt['length']
    if type(n) is not int or not 1 <= n <= 262144:
        raise ValueError('Invalid selection length')
    raw = base64.b64decode(receipt['data'], validate=True)
    if len(raw) != (n + 7) // 8 or hashlib.sha256(raw).hexdigest() != receipt['sha256']:
        raise ValueError('Selection receipt hash/coverage mismatch')
    if n % 8 and raw[-1] >> (n % 8):
        raise ValueError('Nonzero unused selection bits')
    result = [i for i in range(n) if raw[i // 8] & (1 << (i % 8))]
    if len(result) != receipt['count']:
        raise ValueError('Selection count mismatch')
    return result


def validate_gate_report(report, frozen, fixtures, fixture_identity):
    """A status string cannot substitute for complete, bound numerical evidence."""
    required = dict(kind='bounded_w8_video_adapter_gate', contract=VIDEO_CONTRACT, status='passed',
        quality_status='not_evaluated', deployment_validated=False,
        parent_gate_sha256=frozen['parent_gate_sha256'], model_identity=frozen['model_identity'],
        parent_source_identity=frozen['parent_source_identity'],
        source_identity=frozen['source_identity'], precision_policy=frozen['policy']['w8_precision_policy'],
        fixture_manifest_sha256=fixture_identity, execution=EXECUTION)
    if any(report.get(k) != v for k, v in required.items()):
        raise ValueError('Video gate identity/precision/execution binding mismatch')
    checks = report.get('checks', {})
    arithmetic = checks.get('arithmetic_shapes', {})
    if (arithmetic.get('status') != 'passed' or arithmetic.get('checked_modules') != 196 or
            checks.get('small_independent_reference', {}).get('passed') is not True):
        raise ValueError('Missing passed arithmetic/independent-reference checks')
    if len(arithmetic.get('real_linear_checks', {})) != 196 or not all(
            call['weight_reconstruction']['passed'] is True and call['packed_vs_fp32']['passed'] is True
            for calls in arithmetic['real_linear_checks'].values() for call in calls):
        raise ValueError('Missing/failed real-linear arithmetic records')
    for calls in arithmetic['real_linear_checks'].values():
        shapes = {r['input_shape'][-2] for r in calls}
        if not {1, 512} <= shapes or not any(1 < size < 512 for size in shapes):
            raise ValueError('Missing 512/ragged/decode arithmetic shapes')
    reference = checks['small_independent_reference']
    if (reference.get('contract') != REFERENCE_CONTRACT or
            reference.get('global_selected_ids_exact') is not True or len(reference.get('features', [])) != 6 or
            reference.get('feature_coverage') != dict(actual=6, expected=6, required=6, passed=True) or
            not all(r.get('passed') is True for r in reference['features']) or any(
                len(reference.get(path + '_replay', [])) != 8 or
                not all(r.get('passed') is True for r in reference[path + '_replay'])
                for path in ('baseline', 'fastv_r050'))):
        raise ValueError('Incomplete independent features/selection/decode replay')
    if (any(reference.get(path + '_greedy_exact') is not True for path in ('baseline', 'fastv_r050')) or
            reference.get('cross_shape_diagnostics', {}).get('blocking') is not False or any(
                len(reference['cross_shape_diagnostics'].get(path + '_replay', [])) != 8
                for path in ('baseline', 'fastv_r050')) or
            not isinstance(reference['cross_shape_diagnostics'].get('global_selected_ids_exact'), bool)):
        raise ValueError('Missing matched-shape greedy proof or cross-shape diagnostic scope')
    if len(report.get('fixtures', [])) != 6 or len(fixtures) != 6:
        raise ValueError('Video gate requires all six fixtures')
    for index, (case, fixture) in enumerate(zip(report['fixtures'], fixtures)):
        if (case.get('index') != index or case.get('suite') != fixture['suite'] or
                case.get('question_identity') != fixture['question_identity'] or
                case.get('sampling_identity') != fixture['sampling_identity'] or
                case.get('no_pruning', {}).get('passed') is not True or
                case['no_pruning'].get('greedy_exact') is not True or
                len(case['no_pruning'].get('logits', [])) != 8 or
                not all(r.get('passed') is True for r in case['no_pruning']['logits'])):
            raise ValueError('Missing/mismatched full-retention fixture evidence')
        for name in ('baseline', 'fastv_r100', 'fastv_r050'):
            row = case.get('paths', {}).get(name, {})
            n, text = row.get('original_input_visual_tokens'), row.get('input_text_tokens')
            if not isinstance(n, int) or not isinstance(text, int) or n + text != fixture['decoder_input_tokens']:
                raise ValueError('Gate decoder input differs from CPU manifest')
            keep = max(1, round(n * .5)) if name == 'fastv_r050' else n
            expected = [n] * 2 + [keep] * 26
            if (row.get('fused_w8_calls', 0) <= 0 or row.get('output_text_tokens') != 8 or
                    row.get('decoder_layer_visual_tokens') != expected or row.get('input_visual_tokens') != keep):
                raise ValueError('Video gate packing/generation/layer coverage mismatch')
            if name != 'baseline':
                if row.get('selection_calls') != int(name == 'fastv_r050'):
                    raise ValueError('Video gate selection phase mismatch')
                if len(unpack_indices(row['selected_positions'])) != text + keep or len(unpack_indices(row['selected_visual_ids'])) != keep:
                    raise ValueError('Video gate selection receipt mismatch')
                expected_cache = [[text + value + step for value in expected] for step in range(8)]
                if row.get('cache_lengths_by_step') != expected_cache:
                    raise ValueError('Video gate cache history mismatch')
    first = report['fixtures'][0]
    count = fixtures[0]['decoder_input_tokens']
    reference_ids = unpack_indices(reference['reference_selected_positions'])
    runtime_ids = unpack_indices(first['paths']['fastv_r050']['selected_positions'])
    if reference_ids != runtime_ids or reference['reference_selected_positions']['length'] != count:
        raise ValueError('Independent reconstructed selection differs from runtime receipt')
    if reference.get('selection_coverage') != dict(actual=len(runtime_ids), expected=len(runtime_ids),
            symmetric_difference=0, missing_text_tokens=0):
        raise ValueError('Independent selection coverage/text proof differs')
    for path in ('baseline', 'fastv_r050'):
        keep = count if path == 'baseline' else len(runtime_ids)
        expected_prompts = [count] * 2 + [keep] * 26
        expected_windows = [[*([512] * (n // 512)), *([n % 512] if n % 512 else []), *([1] * 7)] for n in expected_prompts]
        proof = reference.get(path + '_reference_execution', {})
        if (proof.get('prompt_tokens_by_layer') != expected_prompts or
                proof.get('query_shapes_by_layer') != expected_windows or proof.get('score_layer') != 1 or
                proof.get('prefill_chunk_tokens') != 512 or proof.get('generated_prefix_tokens') != 7 or
                proof.get('prefill_final_norm_rows') != ((count % 512 or 512) if path == 'baseline' else 1) or
                proof.get('dynamic_cache_used') is not False):
            raise ValueError('Independent reference query shapes/cache contract differs')
    profiles = report.get('profile', [])
    if len(profiles) != 2 or {r.get('fixture_index') for r in profiles} != {0, 2}:
        raise ValueError('Video gate requires both performance probes')
    for profile in profiles:
        for method in ('baseline', 'fastv'):
            records = [profile.get('warmups', {}).get(method, {})] + profile.get('repeats', {}).get(method, [])
            if len(records) != 4 or any(r.get('fused_w8_calls', 0) <= 0 or r.get('output_text_tokens') != 32 or
                    not isinstance(r.get('model_seconds'), (int, float)) or not math.isfinite(r['model_seconds']) or
                    r['model_seconds'] <= 0 for r in records):
                raise ValueError('Incomplete uninstrumented packed-W8 profile')
        ratios = [a['model_seconds'] / b['model_seconds'] for a, b in
                  zip(profile['repeats']['baseline'], profile['repeats']['fastv'])]
        expected = dict(paired_speedups=ratios, median_speedup=statistics.median(ratios),
                        minimum_speedup=min(ratios), maximum_speedup=max(ratios))
        if any(profile.get(k) != value for k, value in expected.items()):
            raise ValueError('Video profile speedup summary differs from measured repeats')
    return report

