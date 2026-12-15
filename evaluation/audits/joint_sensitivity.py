"""Matched video sensitivity to joint 002 failures and the original size limit."""
from collections import defaultdict
import gzip
import json
import math

from evaluation.protocols import postquant_images as p

REFERENCES = ('baseline', 'fastv')
FLAGS = ('failed_002', 'matrix_failure_002', 'over_256_mib')


def video_summary(t):
    return {k:t[k] for k in ('index','source_index','question_identity','expansion_weight',
                             'correct','model_seconds')}


def record(table, suite, method, t):
    row = video_summary(t)
    row['oversize'] = any(e.get('priority_bytes', 0) > 256 * 1024**2
                          for e in t.get('selection_events', []))
    table.setdefault((suite, method), []).append(row)


def matched(frozen, table):
    failures = defaultdict(list)
    for item in frozen['recovery']['failed_questions']:
        failures[item['suite'], item['index']].append(item)
    for suite, manifest in frozen['videos'].items():
        for method in REFERENCES:
            for path in sorted((p.STATIC / p.cell(suite, method)).glob('telemetry-*.jsonl.gz')):
                with gzip.open(path) as stream:
                    for line in stream:
                        record(table, suite, method, json.loads(line))
        methods = REFERENCES + p.METHODS
        streams = [table[suite, m] for m in methods]
        for i, (item, *values) in enumerate(zip(manifest['selected'], *streams, strict=True)):
            for r in values:
                p.require(r['index'] == i and r['question_identity'] == item['question_identity']
                          and r['source_index'] == item['index'] and r['correct'] in (0,1)
                          and 0 < r['model_seconds'] < math.inf and r['expansion_weight'] == item['expansion_weight'],
                          'Unmatched sensitivity question')
            failed = failures[suite, i]
            yield dict(suite=suite, index=i, source_index=item['index'], question_identity=item['question_identity'],
                       video_identity=item['video_identity'], weight=item['expansion_weight'],
                       failed_002=bool(failed), matrix_failure_002=any(f['matrix_limit'] for f in failed),
                       over_256_mib=any(r['oversize'] for r in values),
                       methods=dict(zip(methods, values)))


def totals(rows, method, ref, weighted):
    values = [0.] * 5
    for r in rows:
        w = r['weight'] if weighted else 1.
        a, b = r['methods'][method], r['methods'][ref]
        for i,x in enumerate((1, a['correct'], b['correct'], a['model_seconds'], b['model_seconds'])):
            values[i] += w*x
    return values


def metrics(t):
    n, a, b, sec, base = t
    if not n:
        return None
    return dict(weight_sum=n, accuracy_pct=100*a/n, control_accuracy_pct=100*b/n,
                accuracy_delta_pp=100*(a-b)/n, model_seconds=sec, control_model_seconds=base,
                seconds_saved=base-sec, time_saved_pct=100*(1-sec/base), speedup=base/sec)


def impact(full, rest):
    a, b = metrics(full), metrics(rest)
    if not a or not b:
        return None
    return dict(accuracy_delta_pp=a['accuracy_delta_pp']-b['accuracy_delta_pp'],
                time_saved_pp=a['time_saved_pct']-b['time_saved_pct'],
                speedup_change=a['speedup']-b['speedup'])


def contrast(rows, flag, method, ref, weighted):
    selected = [r for r in rows if r[flag]]
    rest = [r for r in rows if not r[flag]]
    def total(group):
        return totals(group, method, ref, weighted)
    all_t, rest_t = total(rows), total(rest)
    effect = impact(all_t, rest_t) if selected else None
    clips = defaultdict(list)
    for row in rows:
        clips[row['video_identity']].append(row)
    n_flagged = len({r['video_identity'] for r in selected})
    result = dict(method=method, control=ref, weighted=weighted,
                  all=metrics(all_t), flagged=metrics(total(selected)), excluding_flagged=metrics(rest_t),
                  inclusion_effect=effect, flagged_clips=n_flagged, clips=len(clips))
    # Exploratory paired leave-one-clip-out uncertainty. No interval for a singleton group.
    if n_flagged >= 2 and len({r['video_identity'] for r in rest}) >= 2:
        def minus(values, remove):
            return [x-y for x,y in zip(values, remove)]
        estimates = [impact(minus(all_t, total(group)),
                            minus(rest_t, total(r for r in group if not r[flag])))
                     for group in clips.values()]
        n = len(estimates)
        intervals = {}
        for key, value in effect.items():
            mean = sum(x[key] for x in estimates)/n
            se = math.sqrt((n-1)/n * sum((x[key]-mean)**2 for x in estimates))
            intervals[key] = [value-1.96*se, value+1.96*se]
        result['exploratory_clip_jackknife_95'] = intervals
    return result


def report(frozen, table):
    rows = list(matched(frozen, table))
    flags = []
    for row in rows:
        if any(row[k] for k in FLAGS):
            outcomes = {m:{k:t[k] for k in ('correct','model_seconds','oversize')}
                        for m,t in row['methods'].items()}
            flags.append(dict(row, methods=outcomes))
    groups = {}
    for suite in [*frozen['videos'], 'pooled_video']:
        subset = [r for r in rows if suite == 'pooled_video' or r['suite'] == suite]
        groups[suite] = {}
        for flag in FLAGS:
            n = sum(r[flag] for r in subset)
            groups[suite][flag] = dict(questions=len(subset), flagged_questions=n, comparisons=[
                contrast(subset, flag, method, ref, weighted)
                for method in p.METHODS for ref in REFERENCES for weighted in (False, True)] if n else [])
    return dict(flagged_questions=flags, groups=groups,
                scope='Matched video questions. Flags apply across all arms. Model time excludes retries and profiling.',
                interpretation='Inclusion effect is all minus excluding flagged. Weighted subsets normalize by included weights. '
                'Paired clip jackknife intervals are exploratory, unadjusted, and omitted with fewer than two clips in either group.')
