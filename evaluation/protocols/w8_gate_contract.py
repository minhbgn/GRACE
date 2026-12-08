"""Versioned acceptance of W8 arithmetic/adapter evidence, separate from quality."""

W8_GATE_CONTRACT = 'w8_fp32_oracle_v2'


def arithmetic_status(records, expected_names, kernel_checks):
    """Require complete module coverage and both real prefill and decode calls."""
    failures = []
    if set(records) != set(expected_names) or not expected_names:
        failures.append('Incomplete or unexpected real-linear module coverage')
    if not kernel_checks or not all(item.get('passed') is True for item in kernel_checks):
        failures.append('Synthetic kernel checks missing or failed')
    for name, calls in records.items():
        if not calls or not {'prefill', 'decode'}.issubset({item.get('phase') for item in calls}):
            failures.append(f'{name}: missing prefill/decode arithmetic evidence')
        for index, call in enumerate(calls):
            if call.get('weight_reconstruction', {}).get('passed') is not True:
                failures.append(f'{name} call {index}: nonexact weight reconstruction')
            if call.get('packed_vs_fp32', {}).get('passed') is not True:
                failures.append(f'{name} call {index}: FP32-reference arithmetic mismatch')
    return dict(status='failed' if failures else 'passed', failures=failures,
        checked_modules=len(records), expected_modules=len(expected_names),
        checked_calls=sum(len(calls) for calls in records.values()))


def finalize_gate(report):
    """Dense/packed drift cannot waive a failed check or claim quality validation."""
    checks = report.setdefault('checks', {})
    mandatory = ('arithmetic', 'adapter')
    passed = report.get('contract') == W8_GATE_CONTRACT and all(
        checks.get(name, {}).get('status') == 'passed' for name in mandatory)
    report.update(status='passed' if passed else 'failed',
        quality_status='not_evaluated', deployment_validated=False,
        accepted_for='bounded measurement; quality equivalence requires separate paired evidence')
    return passed


def gate_summary(report):
    """Retain every failed module name, with five detailed worst calls to share."""
    linears = report.get('real_linear_checks', {})
    calls = [(name, index, call) for name, values in linears.items()
             for index, call in enumerate(values)]
    worst = sorted(calls, key=lambda item: item[2]['packed_vs_fp32'].get('rms', float('inf')),
                   reverse=True)[:5]
    keys = ('status', 'contract', 'source_commit', 'source_identity', 'model_identity',
            'image_sha256', 'environment', 'precision_settings', 'attention', 'score_layer',
            'checks', 'quality_status', 'deployment_validated', 'accepted_for',
            'reference_default_vs_full_accumulation', 'packed_vs_reference_logits',
            'packed_native_vs_reference_full_accumulation', 'error_type', 'error', 'limitation')
    result = {key: report.get(key) for key in keys}
    result.update(kind='w8_correctness_summary_v2',
        failed_fp32_linears=sorted({name for name, _, call in calls
            if not call['packed_vs_fp32'].get('passed')}),
        nonexact_cuda_weights=sorted({name for name, _, call in calls
            if not call['weight_reconstruction'].get('passed')}),
        worst_fp32_calls=[dict(name=name, invocation=index, **call) for name, index, call in worst])
    return result
