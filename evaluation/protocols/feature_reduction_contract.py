"""Supplemental method gate, independent of the existing W8 arithmetic gate."""
from pathlib import Path

from evaluation.protocols.feature_selectors import config_from_policy
from evaluation.protocols.qat_w8_runtime import file_sha256


CONTRACT = 'qwen3vl_feature_reduction_v1'
SOURCES = ('evaluation/protocols/feature_selectors.py',
           'evaluation/protocols/feature_reduction_runtime.py',
           'evaluation/protocols/feature_reduction_contract.py',
           'evaluation/tests/feature_reduction_checks.py',
           'evaluation/tests/check_feature_reduction.py',
           'evaluation/provenance/feature_reduction/references.json',
           'evaluation/provenance/feature_reduction/selector_fixtures.json',
           'evaluation/audits/export_run_audit.py',
           'evaluation/runners/run_token_reduction_matrix.py')


def source_identity():
    root = Path(__file__).resolve().parents[2]
    return {name: file_sha256(root / name) for name in SOURCES}


def configurations(methods, ratios, options, allow_fp16=False):
    return [config_from_policy(method, ratio, options, allow_fp16).payload()
            for method in methods for ratio in ratios if ratio != 1.]


def validate_gate(report, *, methods, ratios, options, w8_gate_hash, attention, runtime, allow_fp16):
    if report.get('status') != 'passed' or report.get('contract') != CONTRACT:
        raise ValueError('Passed supplemental DART/SparseVLM gate required')
    if report.get('source_identity') != source_identity():
        raise ValueError('Feature reduction gate sources changed')
    if (report.get('w8_gate_sha256') != w8_gate_hash or report.get('attention') != attention
            or report.get('runtime') != runtime or report.get('allow_fp16') != allow_fp16):
        raise ValueError('Feature reduction gate W8 identity/backend/precision differs')
    requested = configurations(methods, ratios, options, allow_fp16)
    checks = report.get('checks', [])
    for config in requested:
        matches = [c for c in checks if c.get('config') == config]
        if len(matches) != 1 or matches[0].get('status') != 'passed':
            raise ValueError('Supplemental gate does not cover requested method/configuration')
        check = matches[0]
        for key in ('native_checks', 'pruned_replay_checks'):
            records = check.get(key, [])
            if len(records) != 4 or any(r.get('passed') is not True or r.get('greedy_exact') is not True for r in records):
                raise ValueError('Supplemental gate lacks complete passing native/replay evidence')
        telemetry = check.get('telemetry', {})
        visual = telemetry.get('decoder_layer_visual_tokens', [])
        if (check.get('repeat_exact') is not True or check.get('failures') != [] or
                telemetry.get('method_config') != config or
                telemetry.get('selection_calls') != len(config['score_layers']) or
                len(telemetry.get('selection_events', [])) != len(config['score_layers']) or
                not visual or min(visual) >= visual[0]):
            raise ValueError('Supplemental gate lacks repeated selection/physical reduction evidence')
        calls = check.get('fused_w8_calls')
        if runtime == 'packed' and (type(calls) is not int or calls <= 0):
            raise ValueError('Supplemental gate lacks actual packed W8 execution')
    if not requested or report.get('quality_status') != 'not_evaluated' or report.get('deployment_validated') is not False:
        raise ValueError('Invalid supplemental gate scope')
    return report
