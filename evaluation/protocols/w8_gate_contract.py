"""Versioned acceptance of W8 arithmetic/adapter evidence, separate from quality."""

W8_GATE_CONTRACT = 'w8_fp32_oracle_v3_dtype_scope'


def precision_policy(allow_fp16=False):
    """Permission is separate from the unchanged BF16 model loading policy."""
    if type(allow_fp16) is not bool:
        raise ValueError('allow_fp16 must be an explicit boolean')
    return dict(allow_fp16=allow_fp16, model_dtype='torch.bfloat16',
        synthetic_dtypes=(['torch.float16', 'torch.bfloat16'] if allow_fp16
                          else ['torch.bfloat16']))


def arithmetic_status(records, expected_names, kernel_checks, *, allow_fp16=False):
    """Require complete module coverage and both real prefill and decode calls."""
    failures = []
    if set(records) != set(expected_names) or not expected_names:
        failures.append('Incomplete or unexpected real-linear module coverage')
    if not kernel_checks or not all(item.get('passed') is True for item in kernel_checks):
        failures.append('Synthetic kernel checks missing or failed')
    if {item.get('dtype') for item in kernel_checks} != set(precision_policy(allow_fp16)['synthetic_dtypes']):
        failures.append('Synthetic dtype coverage differs from requested precision scope')
    for name, calls in records.items():
        if not calls or not {'prefill', 'decode'}.issubset({item.get('phase') for item in calls}):
            failures.append(f'{name}: missing prefill/decode arithmetic evidence')
        for index, call in enumerate(calls):
            if call.get('weight_reconstruction', {}).get('passed') is not True:
                failures.append(f'{name} call {index}: nonexact weight reconstruction')
            if call.get('packed_vs_fp32', {}).get('passed') is not True:
                failures.append(f'{name} call {index}: FP32-reference arithmetic mismatch')
            if call.get('packed_vs_fp32', {}).get('actual_dtype') != 'torch.bfloat16':
                failures.append(f'{name} call {index}: expected actual BF16 model arithmetic')
    return dict(status='failed' if failures else 'passed', failures=failures,
        checked_modules=len(records), expected_modules=len(expected_names),
        checked_calls=sum(len(calls) for calls in records.values()))


def finalize_gate(report):
    """Dense/packed drift cannot waive a failed check or claim quality validation."""
    checks = report.setdefault('checks', {})
    mandatory = ('arithmetic', 'adapter')
    passed = report.get('contract') == W8_GATE_CONTRACT and all(
        checks.get(name, {}).get('status') == 'passed' for name in mandatory)
    # Requested supplemental adapter checks cannot fail or remain unrun while
    # the report still advertises a passed gate.
    passed = passed and all(check.get('status') == 'passed' for check in checks.values())
    policy = report.get('precision_policy', {})
    passed = (passed and isinstance(policy, dict) and type(policy.get('allow_fp16')) is bool
              and policy == precision_policy(policy['allow_fp16']))
    report.update(status='passed' if passed else 'failed',
        quality_status='not_evaluated', deployment_validated=False,
        accepted_for=('bounded measurement; quality equivalence requires separate paired evidence'
                      if passed else 'none; correctness gate failed'))
    return passed


def gate_summary(report):
    """Retain every failed module name, with five detailed worst calls to share."""
    linears = report.get('real_linear_checks', {})
    calls = [(name, index, call) for name, values in linears.items()
             for index, call in enumerate(values)]
    worst = sorted(calls, key=lambda item: item[2]['packed_vs_fp32'].get('rms', float('inf')),
                   reverse=True)[:5]
    keys = ('status', 'contract', 'precision_policy', 'source_commit', 'source_identity', 'model_identity',
            'image_sha256', 'environment', 'precision_settings', 'attention', 'score_layer',
            'checks', 'quality_status', 'deployment_validated', 'accepted_for',
            'reference_default_vs_full_accumulation', 'packed_vs_reference_logits',
            'packed_native_vs_reference_full_accumulation', 'error_type', 'error', 'limitation')
    result = {key: report.get(key) for key in keys}
    # Preserve every failing synthetic case; real-activation successes cannot
    # explain a synthetic failure. Older compact summaries omitted this evidence.
    kernels = report.get('kernel_checks')
    result['synthetic_kernel_checks'] = dict(
        available=isinstance(kernels, list),
        total=len(kernels) if isinstance(kernels, list) else None,
        passed=sum(item.get('passed') is True for item in kernels) if isinstance(kernels, list) else None,
        failed_cases=[dict(case_index=index, **item) for index, item in enumerate(kernels or [])
                      if item.get('passed') is not True])
    result.update(kind='w8_correctness_summary_v3',
        failed_fp32_linears=sorted({name for name, _, call in calls
            if not call['packed_vs_fp32'].get('passed')}),
        nonexact_cuda_weights=sorted({name for name, _, call in calls
            if not call['weight_reconstruction'].get('passed')}),
        worst_fp32_calls=[dict(name=name, invocation=index, **call) for name, index, call in worst])
    return result
