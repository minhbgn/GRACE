"""Supplemental bounded adapter checks; called by the manual W8 CUDA gate."""
import torch

from evaluation.protocols.dynamic_fastv_runtime import DynamicFastV, GENERATION_MODE, dynamic_fastv_greedy
from evaluation.protocols.fastv_runtime import FastVConfig, StaticFastV
from evaluation.protocols.w8_parity_diagnostics import comparison_stats


def append_token(model, features, token, position):
    """Independent reference prefix assembly, preserving original visual inputs."""
    hidden, positions, mask, deep = features
    embedding = model.model.get_input_embeddings()(token)
    return (torch.cat((hidden, embedding), dim=1),
            torch.cat((positions, positions.new_full((3, 1, 1), position)), dim=-1),
            torch.cat((mask, mask.new_zeros((1, 1))), dim=1), deep)


def native_uncached_logits(model, features):
    hidden, positions, mask, deep = features
    physical = torch.arange(hidden.shape[1], device=hidden.device)[None, None]
    output = model.model.language_model(inputs_embeds=hidden,
        position_ids=torch.cat((physical, positions), dim=0),
        attention_mask=torch.ones(hidden.shape[:2], device=hidden.device, dtype=torch.long),
        visual_pos_masks=mask, deepstack_visual_embeds=deep or None,
        use_cache=False, return_dict=True)
    return model.lm_head(output.last_hidden_state[:, -1:])


def dynamic_adapter_checks(model, features, score_layer, progress, result=None):
    """Native no-op oracle plus forced-subset replay of each dynamic decision.

    The pruned replay shares the static architecture loop, so it is structural
    evidence, not an independent oracle for pruning quality. CPU fixtures force
    candidate re-entry and separately inspect M-RoPE/DeepStack alignment.
    """
    result = {} if result is None else result
    result.update(status='running', generation_mode=GENERATION_MODE,
                  score_layer=score_layer, retention=.5, failures=[])
    failures = result['failures']
    next_position = int(features[1].max()) + 1
    full = DynamicFastV(model, features, FastVConfig(1., score_layer))
    prefix, embedding = features, None
    result['native_uncached_checks'] = []
    for step in range(8):
        progress.event('dynamic_no_pruning_check', repeat=step + 1)
        expected = native_uncached_logits(model, prefix)
        actual = full.forward(embedding)
        record = comparison_stats(actual, expected, rtol=.01, atol=.01)
        record['greedy_exact'] = bool(torch.equal(actual.argmax(-1), expected.argmax(-1)))
        result['native_uncached_checks'].append(record)
        if not record['passed'] or not record['greedy_exact']:
            failures.append(f'Dynamic full-retention native comparison failed at step {step}')
        token = expected.argmax(-1)
        prefix = append_token(model, prefix, token, next_position + step)
        embedding = model.model.get_input_embeddings()(token)
    config = FastVConfig(.5, score_layer)
    state = DynamicFastV(model, features, config)
    prefix, embedding = features, None
    result['fixed_subset_replay_checks'] = []
    for step in range(8):
        progress.event('dynamic_pruned_replay_check', repeat=step + 1)
        actual = state.forward(embedding)
        selected = state.positions_by_step[-1] + list(range(features[0].shape[1], prefix[0].shape[1]))
        reference = StaticFastV(model, prefix, config)
        expected = reference.forward(use_cache=False,
            fixed_indices=torch.tensor(selected, device=features[0].device))
        record = comparison_stats(actual, expected, rtol=.01, atol=.01)
        result['fixed_subset_replay_checks'].append(record)
        if not record['passed']:
            failures.append(f'Dynamic fixed-subset replay failed at step {step}')
        token = actual.argmax(-1)
        prefix = append_token(model, prefix, token, next_position + step)
        embedding = model.model.get_input_embeddings()(token)
    first, trace = dynamic_fastv_greedy(model, features, 8, set(), config, fixed=True)
    repeated, repeated_trace = dynamic_fastv_greedy(model, features, 8, set(), config, fixed=True)
    result['repeat_request_exact'] = bool(torch.equal(first, repeated) and
        trace['retained_original_visual_ids_by_step'] == repeated_trace['retained_original_visual_ids_by_step'])
    expected_budget = max(1, round(int(features[2].sum()) * .5)) if bool(features[2].any()) else 0
    result['per_step_budget_exact'] = all(len(ids) == expected_budget for ids in trace['retained_original_visual_ids_by_step'])
    result['selection_each_step'] = trace['selection_calls'] == (8 if expected_budget else 0)
    result['no_persistent_kv'] = trace['final_kv_bytes'] == 0
    result['dynamic_fastv'] = trace
    for key in ('repeat_request_exact', 'per_step_budget_exact', 'selection_each_step', 'no_persistent_kv'):
        if not result[key]:
            failures.append(key)
    result['status'] = 'failed' if failures else 'passed'
    return result
