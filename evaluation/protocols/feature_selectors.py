"""Independent DART / SparseVLM selector adaptations; see method provenance.

All ranking/rank/clustering arithmetic is FP32. Stable input-order ranking ties
replace topk ties and clustering noise. DART records reference set pivot order.
No live KV is accessed.
"""
from dataclasses import dataclass, asdict
import math

import torch
import torch.nn.functional as F


METHODS = ('dart', 'sparsevlm_fixed', 'sparsevlm')


@dataclass(frozen=True)
class ReductionConfig:
    method: str
    retention: float
    score_layers: tuple[int, ...] = (1,)
    image_pivots: int = 4
    text_pivots: int = 4
    recycle_fraction: float = .3
    cluster_fraction: float = .1
    rank_rtol: float = 1e-5
    rank_atol: float = 1e-8
    allow_fp16: bool = False

    def validate(self, layers):
        if self.method not in METHODS or not math.isfinite(self.retention) or not 0 < self.retention <= 1:
            raise ValueError('Invalid feature reduction method/retention')
        if (not self.score_layers or tuple(sorted(set(self.score_layers))) != self.score_layers
                or any(type(i) is not int or not 0 <= i < layers - 1 for i in self.score_layers)):
            raise ValueError('score_layers must be increasing zero-based layers with a later layer')
        if self.method != 'sparsevlm' and len(self.score_layers) != 1:
            raise ValueError('DART and fixed-budget ablation require exactly one event')
        if any(type(i) is not int or i < 0 for i in (self.image_pivots, self.text_pivots)) or self.image_pivots + self.text_pivots == 0:
            raise ValueError('Require nonnegative pivot counts and at least one pivot')
        for name in ('recycle_fraction', 'cluster_fraction'):
            value = getattr(self, name)
            if not math.isfinite(value) or not 0 <= value <= 1:
                raise ValueError(f'{name} must be in [0,1]')
        if any(not math.isfinite(x) or x < 0 for x in (self.rank_rtol, self.rank_atol)):
            raise ValueError('Rank tolerances must be finite and nonnegative')
        if type(self.allow_fp16) is not bool:
            raise ValueError('allow_fp16 must be boolean')

    def payload(self):
        return dict(asdict(self), score_layers=list(self.score_layers))


def config_from_policy(method, retention, policy, allow_fp16=False):
    options = dict(policy[method])
    options['score_layers'] = tuple(options.get('score_layers', [1]))
    return ReductionConfig(method, retention, allow_fp16=allow_fp16, **options)


def finite(*tensors):
    if any(not bool(torch.isfinite(t).all()) for t in tensors):
        raise ValueError('Nonfinite selector inputs')


def rank_ids(values, count, *, largest=True):
    return torch.argsort(values, descending=largest, stable=True)[:count]


def dart_select(normalized_hidden, keys, visual_mask, config):
    """K-L1 pivots, then sequential least-cosine-duplicate visual candidates.

    Reference quota floor(N*r / total_pivots) PLUS image pivots; nominal r
    is not exact K/N. Small pools cap pivot counts and each quota explicitly.
    Text pivot candidates are all prompt positions after the image span.
    """
    finite(normalized_hidden, keys)
    visual = visual_mask.nonzero().flatten()
    text = torch.arange(int(visual[-1]) + 1, len(visual_mask), device=visual.device)
    ni, nt = min(config.image_pivots, len(visual)), min(config.text_pivots, len(text))
    if ni + nt == 0:
        raise ValueError('DART has no eligible pivot candidates')
    norms = keys.float().abs().sum(-1)
    image_pivots = visual[rank_ids(norms[visual], ni)]
    text_pivots = text[rank_ids(norms[text], nt)]
    # The reference iterates list(set(image_pivots + text_pivots)); pivot order
    # changes this sequential algorithm even without score ties. Preserve that
    # convention and record the actual order rather than silently sorting it.
    pivots = torch.tensor(list(set(image_pivots.tolist() + text_pivots.tolist())), device=visual.device)
    selected = torch.zeros_like(visual_mask)
    selected[image_pivots] = True
    quota = math.floor(len(visual) * config.retention / len(pivots))
    unit = F.normalize(normalized_hidden.float(), dim=-1, eps=1e-8)
    quotas = []
    for pivot in pivots:
        candidates = (visual_mask & ~selected).nonzero().flatten()
        take = min(quota, len(candidates))
        similarity = unit[candidates] @ unit[pivot]
        selected[candidates[rank_ids(similarity, take, largest=False)]] = True
        quotas.append(take)
    # Minimum-one safeguard for text-only pivots and a rounded-to-zero budget.
    if not bool(selected.any()):
        similarity = unit[visual] @ unit[pivots[0]]
        selected[visual[rank_ids(similarity, 1, largest=False)]] = True
    indices = (~visual_mask | selected).nonzero().flatten()
    return indices, dict(pivot_positions=pivots.tolist(), image_pivot_positions=image_pivots.tolist(),
        text_pivot_positions=text_pivots.tolist(), per_pivot_quota=quota, actual_quotas=quotas,
        nominal_retention=config.retention, actual_visual_tokens=int(selected.sum()),
        budget_rule='floor(N*r/P) per pivot plus image pivots; cap candidates; minimum one',
        pivot_feature='post-QK-norm M-RoPE keys from score layer; no GQA repetition',
        duplication_feature='final decoder norm of score-layer output including DeepStack')


def select_raters(embeddings, visual_mask):
    """Paper Eq. 6/7, raw projected visual and post-image text embeddings.

    Above-mean selection follows author code; ties/all-flat fall back to the
    first highest scorer, preventing an empty-rater mean/NaN.
    """
    finite(embeddings)
    visual = visual_mask.nonzero().flatten()
    text = torch.arange(int(visual[-1]) + 1, len(visual_mask), device=visual.device)
    if not len(text):
        raise ValueError('SparseVLM requires post-image text raters')
    relation = (embeddings[visual].float() @ embeddings[text].float().T).softmax(-1).mean(0)
    selected = text[relation > relation.mean()]
    return selected if len(selected) else text[rank_ids(relation, 1)]


def density_clusters(features, count):
    """Paper density peaks with deterministic ties and sum reconstruction.

    k=count nearest neighbors includes self, matching the reference code's
    density neighborhood. Nearest-center assignment uses Euclidean distances
    as in author code; paper prose says cosine. No random perturbation.
    """
    finite(features)
    n = len(features)
    if not 1 <= count <= n:
        raise ValueError('Invalid recycle cluster count')
    distances = torch.cdist(features.float(), features.float()) / math.sqrt(features.shape[-1])
    nearest = distances.sort(dim=-1, stable=True).values[:, :count]
    density = (-nearest.square().mean(-1)).exp()
    order = rank_ids(density, n)
    priority = torch.empty_like(order)
    priority[order] = torch.arange(n, device=order.device)
    higher = priority[None, :] < priority[:, None]
    delta = distances.masked_fill(~higher, float('inf')).min(-1).values
    delta[order[0]] = distances[order[0]].max()
    centers = rank_ids(density * delta, count)
    assignment = distances[:, centers].argmin(-1)
    assignment[centers] = torch.arange(count, device=centers.device)
    merged = features.new_zeros((count, features.shape[-1])).float()
    merged.index_add_(0, assignment, features.float())
    return merged.to(features.dtype), centers, assignment


def sparse_plan(priority, visual_hidden, config):
    """Rank-adaptive paper Eq. 8, or explicitly fixed-budget ranking ablation.

    Returns kept visual ranks and disjoint recycled groups. The rank tolerance,
    floor rounding, min-one guard and center rounding are explicit adaptations.
    r controls lambda=1-r in rank mode; it is NOT final retained fraction.
    """
    finite(priority, visual_hidden)
    if priority.ndim != 2 or not len(priority) or priority.shape[1] != len(visual_hidden):
        raise ValueError('Invalid rater/visual priority matrix')
    n = len(visual_hidden)
    rank = int(torch.linalg.matrix_rank(priority.float(), atol=config.rank_atol, rtol=config.rank_rtol))
    if config.method == 'sparsevlm_fixed':
        keep_count = max(1, round(n * config.retention))
    else:
        deletions = min(n - 1, math.floor((1 - config.retention) * (n - rank)))
        keep_count = n - deletions
    scores = priority.float().mean(0)
    ranked = rank_ids(scores, n)
    kept, dropped = ranked[:keep_count].sort().values, ranked[keep_count:]
    groups, centers = [], []
    if config.method == 'sparsevlm' and len(dropped) and config.recycle_fraction and config.cluster_fraction:
        recycled = dropped[:min(len(dropped), math.floor(len(dropped) * config.recycle_fraction) + 1)]
        count = min(len(recycled), math.floor(len(recycled) * config.cluster_fraction) + 1)
        _, center_ranks, assignment = density_clusters(visual_hidden[recycled], count)
        groups = [recycled[assignment == i] for i in range(count)]
        centers = recycled[center_ranks].tolist()
    return kept, groups, centers, dict(priority_rank=rank, rank_rtol=config.rank_rtol,
        rank_atol=config.rank_atol, lambda_value=1 - config.retention,
        ranked_kept_visual_tokens=len(kept), deleted_visual_tokens=len(dropped),
        recycled_source_tokens=sum(len(g) for g in groups), recycled_clusters=len(groups),
        output_visual_tokens=len(kept) + len(groups), reconstruction='sum',
        budget_rule=('max(1, round(N*r))' if config.method == 'sparsevlm_fixed' else
                     'N-floor((1-r)*(N-rank(P))), minimum one, plus recycled clusters'))
