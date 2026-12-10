"""Uncached full-prefix dynamic FastV adaptation for frozen Qwen3-VL.

The visual encoder runs once. Every output decision replays the ORIGINAL
visual/text embeddings plus generated text through the decoder, then selects
at the same layer/budget as static FastV. No pruned state is reused across
decisions: discarded candidates can return, including their DeepStack features.
This is a correctness-first adaptation, not a cached acceleration claim.
"""
from __future__ import annotations

import time

import torch

from evaluation.protocols.fastv_runtime import StaticFastV


GENERATION_MODE = 'uncached_full_prefix'


class DynamicFastV:
    """Request-local full candidate pool and per-decision selection trace."""
    def __init__(self, model, features, config):
        # Reuse the tested architecture/version/shape/inference contract. This
        # creates an empty cache container; forward below NEVER writes KV.
        initial = StaticFastV(model, features, config)
        self.model, self.config, self.features = model, config, features
        self.original_count = initial.original_count
        self.visual_positions = features[2][0].nonzero().flatten().tolist()
        self.next_position = initial.next_position
        self.prefix = features
        self.steps = 0
        self.selector_seconds = 0.
        self.prefix_assembly_seconds = 0.
        self.selection_calls = 0
        self.prefix_lengths = []
        self.positions_by_step = []
        self.visual_ids_by_step = []
        self.layer_tokens_by_step = []
        self.layer_visual_by_step = []
        self.reentered_by_step = []

    def forward(self, embedding=None):
        if self.steps == 0:
            if embedding is not None:
                raise ValueError('Dynamic FastV requires prompt prefill before generated text')
        else:
            if embedding is None or embedding.shape != (1, 1, self.features[0].shape[-1]):
                raise ValueError('Dynamic FastV requires exactly one embedded generated token')
            sync = torch.cuda.synchronize if embedding.is_cuda else lambda: None
            sync(); started = time.perf_counter()
            hidden, positions, mask, deep = self.prefix
            self.prefix = (
                torch.cat((hidden, embedding), dim=1),
                torch.cat((positions, torch.full((3, 1, 1), self.next_position + self.steps - 1,
                    dtype=positions.dtype, device=positions.device)), dim=-1),
                torch.cat((mask, torch.zeros((1, 1), dtype=torch.bool, device=mask.device)), dim=1),
                deep)
            sync(); self.prefix_assembly_seconds += time.perf_counter() - started
        state = StaticFastV(self.model, self.prefix, self.config)
        logits = state.forward(use_cache=False)
        # Compaction only changes the local decoder replay, never self.prefix.
        kept = set(state.indices.tolist())
        visual_ids = [i for i, p in enumerate(self.visual_positions) if p in kept]
        previous = set(self.visual_ids_by_step[-1]) if self.steps else set(visual_ids)
        self.reentered_by_step.append(len(set(visual_ids) - previous))
        self.visual_ids_by_step.append(visual_ids)
        self.positions_by_step.append([i for i in range(self.original_count) if i in kept])
        count = self.prefix[0].shape[1]
        self.prefix_lengths.append(count)
        self.layer_visual_by_step.append(state.layer_visual_tokens)
        self.layer_tokens_by_step.append([
            count if i <= self.config.score_layer else state.indices.numel()
            for i in range(len(state.decoder.layers))])
        self.selector_seconds += state.selector_seconds
        self.selection_calls += state.selection_calls
        self.steps += 1
        return logits

    def telemetry(self):
        layers = len(self.model.model.language_model.layers)
        workloads = [sum(lengths) for lengths in self.layer_tokens_by_step]
        return dict(
            generation_mode=GENERATION_MODE, prefix_evaluations=self.steps,
            prefix_tokens_by_step=self.prefix_lengths,
            recomputed_prefix_tokens=sum(self.prefix_lengths[1:]),
            prefix_assembly_seconds=self.prefix_assembly_seconds,
            selector_seconds=self.selector_seconds, selection_calls=self.selection_calls,
            score_layer=self.config.score_layer, pruning_boundary=self.config.score_layer + 1,
            budget_rounding='max(1, round(N * retention)); stable ID ties',
            retained_original_positions=self.positions_by_step[-1],
            retained_original_positions_by_step=self.positions_by_step,
            retained_original_visual_ids=self.visual_ids_by_step[-1],
            retained_original_visual_ids_by_step=self.visual_ids_by_step,
            reentered_visual_tokens_by_step=self.reentered_by_step,
            decoder_layer_visual_tokens=self.layer_visual_by_step[0],
            decoder_layer_visual_tokens_by_step=self.layer_visual_by_step,
            decoder_layer_tokens_by_step=self.layer_tokens_by_step,
            decoder_token_layer_workload=sum(workloads),
            decode_recompute_token_layer_workload=sum(workloads[1:]),
            cache_lengths_by_step=[[0] * layers for _ in range(self.steps)],
            final_kv_tokens_by_layer=[0] * layers, final_kv_bytes_by_layer=[0] * layers,
            final_kv_tokens=0, final_kv_bytes=0,
            input_visual_tokens=self.layer_visual_by_step[0][-1])


def dynamic_fastv_greedy(model, features, cap, eos_ids, config, fixed=False):
    if type(cap) is not int or cap <= 0:
        raise ValueError('Generation cap must be positive')
    if max(features[0].shape[1], int(features[1].max()) + 1) + cap > model.config.text_config.max_position_embeddings:
        raise ValueError('Original prompt + generation reserve exceeds native context')
    state = DynamicFastV(model, features, config)
    sync = torch.cuda.synchronize if features[0].is_cuda else lambda: None
    tokens, embedding = [], None
    sync(); started = time.perf_counter()
    prefill_seconds = 0.
    for step in range(cap):
        logits = state.forward(embedding)
        if not bool(torch.isfinite(logits).all()):
            raise RuntimeError('Nonfinite dynamic FastV logits')
        token = logits.argmax(-1)
        tokens.append(token[0, 0])
        if step == 0:
            sync(); prefill_seconds = time.perf_counter() - started
        if (not fixed and int(token[0, 0]) in eos_ids) or step + 1 == cap:
            break
        embedding = model.model.get_input_embeddings()(token)
    sync(); elapsed = time.perf_counter() - started
    return torch.stack(tokens)[None], dict(state.telemetry(),
        prefill_seconds=prefill_seconds, decode_seconds=elapsed - prefill_seconds,
        decoder_seconds=elapsed)
