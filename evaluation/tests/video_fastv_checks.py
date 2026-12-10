"""Independent small full-prefix references for the user-run video gate."""
import torch


def extend_prefix(model, features, tokens):
    hidden, positions, mask, deep = features
    if not tokens:
        return features
    ids = torch.tensor([tokens], dtype=torch.long, device=model.model.get_input_embeddings().weight.device)
    embedded = model.model.get_input_embeddings()(ids).to(hidden.device)
    extra = torch.arange(int(positions.max()) + 1, int(positions.max()) + 1 + len(tokens),
                         dtype=torch.long, device=positions.device).expand(3, 1, -1)
    return (torch.cat((hidden, embedded), dim=1), torch.cat((positions, extra), dim=-1),
            torch.cat((mask, torch.zeros((1, len(tokens)), dtype=torch.bool, device=mask.device)), dim=1), deep)


def full_prefix_reference(model, features, *, indices=None, score_layer=1, tokens=()):
    """No cache; never prune raw input or rerank generated prefixes."""
    original_count = features[0].shape[1]
    hidden, positions, mask, deep = extend_prefix(model, features, tokens)
    device = model.model.get_input_embeddings().weight.device
    hidden, positions, mask = hidden.to(device), positions.to(device), mask.to(device)
    deep = [level.to(device) for level in deep]
    decoder = model.model.language_model
    for index, layer in enumerate(decoder.layers):
        count = hidden.shape[1]
        # Match native unpadded SDPA dispatch, independently of the chunked
        # adapter: explicit float masks change GQA/kernel selection.
        causal = (torch.full((count, count), torch.finfo(hidden.dtype).min,
            device=device, dtype=hidden.dtype).triu(1)[None, None]
            if decoder.config._attn_implementation == 'eager' else None)
        hidden = layer(hidden, position_embeddings=decoder.rotary_emb(hidden, positions),
            attention_mask=causal, past_key_values=None, use_cache=False, is_causal=count > 1)
        if index < len(deep):
            hidden = decoder._deepstack_process(hidden, mask, deep[index])
        if index == score_layer and indices is not None:
            selected = torch.cat((torch.as_tensor(indices, device=device),
                torch.arange(original_count, original_count + len(tokens), device=device)))
            ranks = mask[0].long().cumsum(0) - 1
            kept_mask = mask[:, selected]
            visual_ranks = ranks[selected][kept_mask[0]]
            hidden, positions, mask = hidden[:, selected], positions[..., selected], kept_mask
            deep = [level[visual_ranks] for level in deep]
    return model.lm_head(decoder.norm(hidden)[:, -1:])


def score_layer_inputs(model, features, score_layer):
    """Cache-free, full prompt activation/QK-probe reference on a small case."""
    hidden, positions, mask, deep = features
    device = model.model.get_input_embeddings().weight.device
    hidden, positions, mask = hidden.to(device), positions.to(device), mask.to(device)
    deep = [level.to(device) for level in deep]
    decoder = model.model.language_model
    for index, layer in enumerate(decoder.layers):
        rope = decoder.rotary_emb(hidden, positions)
        if index == score_layer:
            return layer.input_layernorm(hidden), rope
        count = hidden.shape[1]
        causal = (torch.full((count, count), torch.finfo(hidden.dtype).min,
            device=device, dtype=hidden.dtype).triu(1)[None, None]
            if decoder.config._attn_implementation == 'eager' else None)
        hidden = layer(hidden, position_embeddings=rope, attention_mask=causal,
            past_key_values=None, use_cache=False, is_causal=count > 1)
        if index < len(deep):
            hidden = decoder._deepstack_process(hidden, mask, deep[index])
    raise ValueError('Missing scoring layer')
