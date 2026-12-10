"""Read-only source verification and immutable import for a reviewed pilot."""
import copy
import json
import shutil
import tempfile
from pathlib import Path

from evaluation.audits.export_run_audit import Evidence, component, safe, sha
from evaluation.protocols.image_pilot import validate_execution

KIND = 'static_fastv_pilot_continuation_v1'
SUITES = ('hallusionbench', 'mmbench', 'scienceqa', 'ai2d', 'mmmu', 'seedbench_img', 'mmstar')


def configuration(row):
    if row['model'] != 'qat_w8' or row['suite'] not in SUITES:
        raise ValueError('Continuation supports only the seven-suite qat_w8 image pilot')
    if (row['method'], row['retention']) not in (('baseline', 1.), ('fastv', .5)):
        raise ValueError('Unexpected pilot configuration')
    return Path('qat_w8') / row['suite'] / f"{row['method']}_r{round(100 * row['retention']):03d}"


def check_cell(run, row, protocol):
    """Verify every completion-listed byte and the scored packed execution."""
    evidence = Evidence(run)
    directory = configuration(row)
    done = evidence.read(directory / 'COMPLETE.json')
    if row.get('result') != done:
        raise ValueError('Source comparison differs from completion')
    subset = protocol['policy']['image_pilot']['suites'][row['suite']]
    if (done['count'], done['sample_identity']) != (subset['count'], subset['sample_identity']):
        raise ValueError('Completed population differs from frozen pilot')
    attempt = directory / component(done['attempt'])
    required = {'job.json', 'validated.json', 'runtime.json', 'results.json', 'telemetry.jsonl', 'exit.json'}
    if not required <= done['sha256'].keys():
        raise ValueError('Missing required source artifacts')
    for name, checksum in done['sha256'].items():
        component(name)
        evidence.check(attempt / name, checksum)
    job = evidence.read(attempt / 'job.json')
    if (job['policy'] != protocol['policy'] or job.get('limit') != protocol['limit'] or
            job.get('w8_runtime') != 'packed' or
            any(job.get(key) != row[key] for key in ('model', 'suite', 'method', 'retention'))):
        raise ValueError('Source job differs from numerical protocol')
    validated = evidence.read(attempt / 'validated.json')
    if validated != {k: v for k, v in done.items() if k not in ('sha256', 'attempt')}:
        raise ValueError('Source validated/completion mismatch')
    if evidence.read(attempt / 'exit.json').get('returncode') != 0:
        raise ValueError('Cannot reuse an unsuccessful worker')
    telemetry = [json.loads(line) for line in safe(Path(run), attempt / 'telemetry.jsonl').read_text().splitlines()]
    if len(telemetry) != done['count'] or [r['index'] for r in telemetry] != list(range(done['count'])):
        raise ValueError('Source telemetry coverage differs')
    validate_execution(job, telemetry)
    evidence.unchanged()
    return done, job


def inspect_source(run, repo, *, verify_artifacts=True):
    run, repo = Path(run), Path(repo)
    evidence = Evidence(run)
    protocol = evidence.read('protocol.json')
    comparison = evidence.read('comparison.json')
    policy = protocol['policy']
    if (protocol.get('limit') is not None or policy.get('w8_runtime') != 'packed' or
            policy.get('attention') != 'sdpa' or policy.get('fastv_score_layer') != 1 or
            policy.get('max_new_tokens') != 256 or policy['w8_precision_policy']['allow_fp16'] or
            policy.get('image_pilot', {}).get('units_per_suite') != 32):
        raise ValueError('Expected the reviewed BF16/SDPA/32-unit/static-r50 pilot')
    for name, checksum in protocol['code'].items():
        if sha(safe(repo, name)) != checksum:
            raise ValueError('Source drift prevents reuse: ' + name)
    rows = comparison['rows']
    expected = {str(Path('qat_w8') / s / m) for s in SUITES for m in ('baseline_r100', 'fastv_r050')}
    if len(rows) != 14 or {str(configuration(row)) for row in rows} != expected:
        raise ValueError('Pilot comparison must contain exactly fourteen unique cells')
    reused, pending = [], []
    for row in rows:
        if row['status'] == 'complete':
            if verify_artifacts:
                check_cell(run, row, protocol)
            reused.append(row)
        elif row['status'] == 'pending' and row.get('result') is None:
            if safe(run, configuration(row) / 'COMPLETE.json').exists():
                raise ValueError('Stale pending row has a completion marker')
            pending.append(row)
        else:
            raise ValueError('Review failed/inconsistent source jobs before continuing')
    evidence.unchanged()
    return protocol, comparison, reused, pending


def initialize(source, output, protocol, comparison, repo, controller_files):
    """Copy verified completed artifacts on the asset machine, never mutate source."""
    source, output, repo = Path(source), Path(output), Path(repo)
    if source.resolve() == output.resolve() or output.resolve().is_relative_to(source.resolve()):
        raise ValueError('Continuation output must be separate from the source matrix')
    receipt = dict(kind=KIND, source_protocol_sha256=sha(source / 'protocol.json'),
                   source_comparison_sha256=sha(source / 'comparison.json'),
                   cutoff_policy='record_and_continue', generation_unchanged=True,
                   quality_pass=False, human_review_required=True, reused=[])
    copied = []
    for row in comparison['rows']:
        if row['status'] != 'complete':
            continue
        done, _ = check_cell(source, row, protocol)
        relative = configuration(row)
        receipt['reused'].append(dict(model=row['model'], suite=row['suite'], method=row['method'],
            marker_sha256=sha(source / relative / 'COMPLETE.json'),
            count=done['count'], output_cutoffs=done['output_cutoffs']))
        copied.append(relative / 'COMPLETE.json')
        copied += [relative / done['attempt'] / name for name in done['sha256']]
    frozen = copy.deepcopy(protocol)
    frozen['continuation'] = receipt
    for path in controller_files:
        frozen['code'][str(Path(path).relative_to(repo))] = sha(path)
    if output.exists():
        existing = json.loads((output / 'protocol.json').read_text())
        if existing != frozen:
            raise ValueError('Existing continuation protocol differs; choose a fresh output')
        for row in comparison['rows']:
            if row['status'] == 'complete':
                check_cell(output, row, frozen)
        return frozen
    copied += [Path('qat_w8/model_provenance.json')]
    copied += [Path('datasets') / (s + '.json') for s in (*SUITES, 'image_assets')]
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix='.pilot_import_', dir=output.parent) as tmp:
        staged = Path(tmp) / 'matrix'
        staged.mkdir()
        for relative in copied:
            original = safe(source, relative)
            checksum = sha(original)
            target = staged / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(original, target)
            if sha(target) != checksum or sha(original) != checksum:
                raise ValueError('Source changed while importing completed bytes')
        (staged / 'protocol.json').write_text(json.dumps(frozen, sort_keys=True, indent=2) + '\n')
        staged.rename(output)
    return frozen


def repetition_stats(tokens):
    """Numeric degeneration hints only; token IDs/content never leave the run."""
    longest = current = 0
    previous = None
    for value in tokens:
        current = current + 1 if value == previous else 1
        longest = max(longest, current)
        previous = value
    return dict(generated_tokens=len(tokens), unique_tokens=len(set(tokens)), longest_identical_run=longest)


def quality_review(output, rows):
    report = dict(kind='pilot_quality_review', human_review_required=True, quality_pass=False,
                  cutoff_policy='record_and_continue', rows=[], complete_cells=0, total_cells=len(rows))
    for row in rows:
        item = {key: row[key] for key in ('model', 'suite', 'method', 'status')}
        if row['status'] == 'complete':
            done = row['result']
            attempt = Path(output) / configuration(row) / component(done['attempt'])
            raw = json.loads((attempt / 'results.json').read_text())['results']
            telemetry = [json.loads(line) for line in (attempt / 'telemetry.jsonl').read_text().splitlines()]
            if len(raw) != len(telemetry) or len(raw) != done['count']:
                raise ValueError('Quality diagnostic coverage differs')
            cutoffs = []
            for index, (answer, measured) in enumerate(zip(raw, telemetry)):
                generation = answer.get('generation') or {}
                if generation.get('truncated'):
                    cutoffs.append(dict(index=index, correct=answer.get('correct'),
                        unresolved=answer.get('unresolved'), max_new_tokens=generation.get('max_new_tokens'),
                        **repetition_stats(measured['generated_token_ids'])))
            if len(cutoffs) != done['output_cutoffs']:
                raise ValueError('Finish reasons disagree with recorded cutoff count')
            item.update(count=done['count'], output_cutoffs=done['output_cutoffs'], cutoffs=cutoffs,
                        score_percent=done['score_percent'], score_delta_pp=row.get('score_delta_pp'),
                        actual_generation_speedup=row.get('actual_generation_speedup'),
                        fixed_output_speedup=row.get('fixed_output_speedup'))
            report['complete_cells'] += 1
        report['rows'].append(item)
    report['execution_complete'] = report['complete_cells'] == len(rows)
    return report
