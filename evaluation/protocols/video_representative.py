"""CPU-only video-cluster manifests and same-reference accuracy/time backtests.

No inference, judge calls, seed search, asset extraction or automatic acceptance.
"""
from collections import defaultdict
import ast
import hashlib
import json
import math
from pathlib import Path
import random
import zipfile

from evaluation.audits.export_run_audit import Evidence, safe, sha

COUNTS = dict(tempcompass=50, videomme=100, videommmu_perception=50,
              videommmu_comprehension=50, videommmu_adaptation=50)
POPULATIONS = dict(tempcompass=1580, videomme=1800, videommmu_perception=300,
                   videommmu_comprehension=300, videommmu_adaptation=300)
VIDEOMMMU_SHA256 = '7b11bcfc0925750ecf57f00c13cc3d71e0a3cd69dc27e827d58f87bdbceec56b'


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def allocation(sizes, count):
    if count < len(sizes) or count > sum(sizes.values()):
        raise ValueError('Budget cannot cover all strata with distinct videos')
    chosen = {key: 1 for key in sizes}
    while sum(chosen.values()) < count:
        eligible = [key for key in sizes if chosen[key] < sizes[key]]
        key = max(eligible, key=lambda k: (sizes[k] / (chosen[k] + 1), k))
        chosen[key] += 1
    return chosen


def select(population, count, seed=42, *, rng=None):
    """Sample videos within metadata/workload strata, one question per video.

    Selection consumes no scores or measured times. pi=(n_h/V_h)/m_video.
    """
    if not population or len({r['index'] for r in population}) != len(population):
        raise ValueError('Need a nonempty, uniquely indexed population')
    if any(type(r['original_visual_tokens']) not in (int, float) or
           not math.isfinite(r['original_visual_tokens']) or r['original_visual_tokens'] <= 0 for r in population):
        raise ValueError('Invalid visual workload metadata')
    videos = defaultdict(list)
    for row in population:
        videos[row['video_identity']].append(row)
    categories = defaultdict(list)
    for video, rows in videos.items():
        category = digest(sorted({r['category_identity'] for r in rows}))
        categories[category].append(video)
    bins = min(5, max(1, count // len(categories)))
    strata = {}
    for category, members in sorted(categories.items()):
        ordered = sorted(members, key=lambda v: (
            sum(r['original_visual_tokens'] for r in videos[v]) / len(videos[v]), v))
        for rank, video in enumerate(ordered):
            quintile = min(bins - 1, rank * bins // len(ordered))
            strata.setdefault(category + '_' + str(quintile), []).append(video)
    quotas = allocation({key: len(value) for key, value in strata.items()}, count)
    rng = rng if rng is not None else random.Random(seed)
    selected, descriptions = [], []
    for name, members in sorted(strata.items()):
        n, total = quotas[name], len(members)
        descriptions.append(dict(stratum_identity=digest(name), population_videos=total,
            selected_videos=n, population_questions=sum(len(videos[v]) for v in members)))
        for video in rng.sample(sorted(members), n):
            row = rng.choice(sorted(videos[video], key=lambda r: r['index']))
            probability = n / total / len(videos[video])
            selected.append(dict(index=row['index'], question_identity=row['question_identity'],
                video_identity=video, stratum_identity=digest(name), inclusion_probability=probability,
                expansion_weight=1 / probability))
    return sorted(selected, key=lambda r: r['index']), descriptions


def manifest(suite, population):
    if suite == 'videomme':
        selected, strata = [], []
        rng = random.Random(42)
        # Exactly 50 short and 50 medium, independent of outcomes/timing.
        for duration in ('short', 'medium'):
            part = [row for row in population if row['category_identity'] == digest(duration)]
            if len(part) != 900:
                raise ValueError('Expected 900 questions per VideoMME duration')
            rows, groups = select(part, 50, rng=rng)
            selected.extend(rows)
            strata.extend(groups)
        return sorted(selected, key=lambda r: r['index']), strata
    return select(population, COUNTS[suite])


def relative_error(estimate, actual):
    if actual == 0:
        return 0. if estimate == 0 else None
    return estimate / actual - 1


def backtest(population, selected, bootstrap=1000):
    if not selected or not population or type(bootstrap) is not int or bootstrap < 1:
        raise ValueError('Need nonempty populations and positive bootstrap count')
    indexed = {r['index']: r for r in population}
    if (len(indexed) != len(population) or len({r['index'] for r in selected}) != len(selected) or
            any(r['index'] not in indexed for r in selected)):
        raise ValueError('Manifest/reference coverage mismatch')
    for item in selected:
        row = indexed[item['index']]
        if any(row[key] != item[key] for key in ('question_identity', 'video_identity')):
            raise ValueError('Manifest identity mismatch')
        if (not math.isfinite(item['inclusion_probability']) or not 0 < item['inclusion_probability'] <= 1 or
                not math.isclose(item['expansion_weight'] * item['inclusion_probability'], 1.)):
            raise ValueError('Invalid inclusion probability/weight')
    keys = ['model_seconds']
    if all(r.get('request_seconds') is not None for r in population):
        keys.append('request_seconds')
    if all(r.get('correct') is not None for r in population):
        keys.append('correct')
    for row in population:
        if any(type(row[key]) not in (int, float, bool) or not math.isfinite(row[key]) or
               (row[key] <= 0 if key != 'correct' else not 0 <= row[key] <= 1) for key in keys):
            raise ValueError('Invalid reference scores/times')
    groups = defaultdict(list)
    for item in selected:
        groups[item['stratum_identity']].append(item)
    rng = random.Random(43)
    distributions = {key: [] for key in keys}
    for _ in range(bootstrap):
        draw = [rng.choice(rows) for rows in groups.values() for _ in rows]
        for key in keys:
            distributions[key].append(sum(r['expansion_weight'] * indexed[r['index']][key] for r in draw))
    result = dict(accuracy_available='correct' in keys, request_time_available='request_seconds' in keys,
                  within_reference_only=True, fresh_w8_timing_validated=False, checks={})
    if any(r.get('request_seconds') is not None for r in population):
        result['checks']['request_time_coverage'] = result['request_time_available']
    for key in keys:
        actual = sum(r[key] for r in population)
        estimate = sum(r['expansion_weight'] * indexed[r['index']][key] for r in selected)
        error = relative_error(estimate, actual)
        values = sorted(distributions[key])
        result[key] = dict(recorded_total=actual, projected_total=estimate, relative_error=error,
                          projected_total_ci95=[values[int(.025 * (len(values)-1))], values[int(.975 * (len(values)-1))]])
        result['checks'][key] = error is not None and abs(error) <= .05 + 1e-12
        if key == 'correct':
            result[key].update(recorded_accuracy=actual / len(population),
                projected_accuracy=estimate / len(population), delta_pp=100 * (estimate - actual) / len(population))
    result['checks']['accuracy_available'] = result['accuracy_available']
    result['passed'] = all(result['checks'].values())
    return result


def load_videommmu_scorers(path):
    """Read only four deterministic helpers from the exact pinned source.

    Like local_scoring.open_helpers, avoid executing module imports/judge setup.
    Saved parsed candidates are evaluated with the original scalar functions.
    """
    if sha(path) != VIDEOMMMU_SHA256:
        raise ValueError('Pinned Video-MMMU scoring source changed')
    names = {'eval_multi_choice', 'eval_open', 'normalize_str', 'check_is_number'}
    nodes = [node for node in ast.parse(Path(path).read_text()).body
             if isinstance(node, ast.FunctionDef) and node.name in names]
    if {node.name for node in nodes} != names:
        raise ValueError('Missing pinned Video-MMMU scoring helpers')
    namespace = {}
    exec(compile(ast.Module(body=nodes, type_ignores=[]), str(path), 'exec'), namespace)
    return namespace


def sample_score(suite, sample, scorers=None):
    # Consume only established numerical per-question fields; never call a judge
    # or infer correctness from response text / the aggregate full-suite score.
    field = 'avg_accuracy' if suite == 'tempcompass' else 'videomme_perception_score' if suite == 'videomme' else 'mmmu_acc'
    value = sample.get(field)
    if isinstance(value, dict):
        if suite.startswith('videommmu') and {'question_type', 'answer', 'parsed_pred'} <= value.keys():
            if scorers is None or value['parsed_pred'] == 'API Error':
                return None
            choice = value['question_type'] in ('multiple-choice', 'perception')
            if not choice and not isinstance(value['parsed_pred'], list):
                return None
            fn = scorers['eval_multi_choice' if choice else 'eval_open']
            return int(fn(value['answer'], value['parsed_pred']))
        allowed = ('rating',) if suite == 'tempcompass' else ('score',) if suite == 'videomme' else ('score', 'correct', 'acc')
        value = next((value[key] for key in allowed if key in value), None)
    if type(value) in (int, float, bool) and math.isfinite(value) and value in (0, 1):
        return int(value)
    return None


def reference_population(repo, suite, rows, selected_reference):
    directory = safe(repo, selected_reference['directory'])
    tracker = Evidence(directory)
    done = tracker.read('COMPLETE.json', selected_reference['marker_sha256'])
    if done['count'] != POPULATIONS[suite] or len(rows) != done['count']:
        raise ValueError('Reference is not the full selected video population')
    from evaluation.audits.export_run_audit import component
    attempt = Path(component(done['attempt']))
    for name, checksum in done['sha256'].items():
        component(name)
        tracker.check(attempt / name, checksum)
    required = {'job.json', 'exit.json', 'telemetry.jsonl', 'video_inputs.jsonl', 'samples.jsonl'}
    if not required <= done['sha256'].keys():
        raise ValueError('Reference lacks required raw numeric alignment artifacts')
    job = tracker.read(attempt / 'job.json')
    if job['model'] != 'qat_w4' or job.get('limit') is not None or job['suite'] != suite or job['method'] != 'baseline':
        raise ValueError('Expected a full W4 no-pruning reference')
    if tracker.read(attempt / 'exit.json').get('returncode') != 0:
        raise ValueError('Reference worker did not succeed')
    def lines(name):
        return [json.loads(line) for line in (directory / attempt / name).read_text().splitlines()]
    telemetry, inputs, samples = (lines(name) for name in ('telemetry.jsonl', 'video_inputs.jsonl', 'samples.jsonl'))
    samples = {r['doc_id']: r for r in samples}
    if len(telemetry) != len(rows) or len(inputs) != len(rows) or len(samples) != len(rows):
        raise ValueError('Reference coverage differs')
    sample_identity = digest(sorted([(s['doc_id'], s['doc_hash'], s['target']) for s in samples.values()], key=lambda r: r[0]))
    if sample_identity != done['sample_identity']:
        raise ValueError('Reference sample identity differs from its completion')
    population = []
    scoring_path = repo / 'third_party/lmms-eval-v0.7.1/lmms_eval/tasks/videommmu/utils.py'
    scorers = load_videommmu_scorers(scoring_path) if suite.startswith('videommmu') else None
    for index, (row, inp, measured) in enumerate(zip(rows, inputs, telemetry)):
        if inp['doc_id'] != index or measured['index'] != index or inp['id'] != row['id'] or index not in samples:
            raise ValueError('Reference/source order mismatch')
        if measured.get('fused_int4_calls', 0) <= 0:
            raise ValueError('Missing historical packed W4 calls')
        original = measured.get('video_adaptation', {}).get('original_policy_visual_tokens',
                    measured['original_input_visual_tokens'])
        population.append(dict(index=index, question_identity=digest(row['id']), video_identity=digest(row['video_id']),
            category_identity=digest(row['category']), original_visual_tokens=original,
            model_seconds=measured['model_seconds'], request_seconds=measured.get('request_seconds'),
            correct=sample_score(suite, samples[index], scorers)))
    if all(r['correct'] is not None for r in population):
        if not math.isclose(100 * sum(r['correct'] for r in population) / len(population), done['score_percent'], abs_tol=.00051):
            raise ValueError('Per-question scores disagree with the full reference metric')
    tracker.unchanged()
    return population, dict(marker_sha256=selected_reference['marker_sha256'],
        artifacts_verified=True, sample_identity=done['sample_identity'],
        scoring_reference_sha256=VIDEOMMMU_SHA256 if scorers else None,
        policy_identity=digest(job['policy']), source_files_verified=len(tracker.files))


def prepare(repo):
    """Collect every suite in one CPU pass, retaining missing/failed checks."""
    from evaluation.protocols.video_protocol import load_suite, DEFAULT_DATA
    from evaluation.protocols.video_population import select_population
    repo = Path(repo)
    catalog_path = repo / 'evaluation/protocols/result_catalog.json'
    catalog = json.loads(catalog_path.read_text())
    report = dict(kind='video_representative_cpu_preparation', seed=42, video_gpu_ready=False,
                  human_review_required=True, catalog_sha256=sha(catalog_path), suites={})
    for suite, count in COUNTS.items():
        item = dict(requested_questions=count, expected_population=POPULATIONS[suite],
                    accepted_for_w8=False, status='not_evaluated')
        report['suites'][suite] = item
        phase = 'population'
        try:
            rows, info = load_suite(suite, DEFAULT_DATA)
            rows, info = select_population(suite, rows, info, True)
            item.update(annotation_sha256=info.get('annotation_sha256', {}),
                        assets_ready=info['status'] == 'ready', available_questions=len(rows))
            if len(rows) != POPULATIONS[suite]:
                item['status'] = 'population_unavailable'
                continue
            phase = 'reference'
            population, receipt = reference_population(repo, suite, rows, catalog['selections'][suite + '/baseline_r100'])
            # Retain the verified numeric population even if a later sampling
            # or backtest check fails, so it can be investigated locally.
            item.update(population_identity=digest([(r['id'], r['video_id'], r['gold'], r['category']) for r in rows]),
                        reference=receipt, population=population)
            phase = 'selection'
            chosen, strata = manifest(suite, population)
            item.update(selected=chosen, strata=strata)
            phase = 'backtest'
            fit = backtest(population, chosen)
            item.update(status='reference_backtest_passed' if fit['passed'] else 'reference_backtest_failed',
                        backtest=fit)
        except FileNotFoundError:
            item['status'] = 'reference_files_unavailable'
        except (ValueError, KeyError, TypeError, AttributeError, OSError, zipfile.BadZipFile) as error:
            # Preserve all-suite collection without copying private paths/errors.
            item['status'] = phase + '_validation_failed'
            item['name'] = type(error).__name__
    return report
