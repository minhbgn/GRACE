"""Bounded method checks usable with tiny CPU or pretrained CUDA models."""
from dataclasses import replace
import torch

from evaluation.protocols.feature_reduction_runtime import FeatureReduction, feature_greedy
from evaluation.tests.dynamic_fastv_checks import append_token, native_uncached_logits


def adapter_checks(model, features, config, steps=4, result=None):
    result = {} if result is None else result
    result.update(config=config.payload(), status='running', failures=[],
                  oracle_scope='native no-op; pruned frozen-plan replay shares architecture loop')
    for no_op in (True, False):
        setting = replace(config, retention=1.) if no_op else config
        state = FeatureReduction(model, features, setting)
        prefix, embedding, records = features, None, []
        result['native_checks' if no_op else 'pruned_replay_checks'] = records
        for step in range(steps):
            actual = state.forward(embedding)
            if no_op:
                expected = native_uncached_logits(model, prefix)
            else:
                reference = FeatureReduction(model, prefix, setting)
                expected = reference.forward(use_cache=False, replay_events=state.replay_events)
            passed = bool(torch.isfinite(actual).all() and torch.isfinite(expected).all()
                          and torch.allclose(actual, expected, rtol=.01, atol=.01))
            exact = bool(torch.equal(actual.argmax(-1), expected.argmax(-1)))
            records.append(dict(passed=passed, greedy_exact=exact,
                                max_abs=float((actual.float() - expected.float()).abs().max())))
            if not passed or not exact:
                result['failures'].append(f'{"native" if no_op else "pruned"} comparison step {step}')
            token = actual.argmax(-1)
            embedding = model.model.get_input_embeddings()(token)
            prefix = append_token(model, prefix, token, int(features[1].max()) + 1 + step)
        result['native_checks' if no_op else 'pruned_replay_checks'] = records
        if not no_op:
            result['telemetry'] = state.telemetry()
    a, first = feature_greedy(model, features, steps, set(), config, fixed=True)
    b, second = feature_greedy(model, features, steps, set(), config, fixed=True)
    repeat = bool(torch.equal(a, b) and first['selection_events'] == second['selection_events'])
    if not repeat:
        result['failures'].append('Repeated requests differ')
    result['repeat_exact'] = repeat
    result['status'] = 'failed' if result['failures'] else 'passed'
    return result
