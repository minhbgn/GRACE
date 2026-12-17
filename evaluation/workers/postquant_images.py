"""Single-cell worker. Checkpoints contain private predictions and stay on the server."""
from contextlib import ExitStack
import hashlib
import json
from pathlib import Path
import sys
from unittest.mock import patch

if __package__ in (None, ''):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from evaluation.protocols import postquant_images as packet
from evaluation.protocols.postquant_images import require, read


def append_record(stream, binding, row, trace):
    # Raw optional category metadata may contain pandas NaN. Numeric telemetry must be finite.
    json.dumps(trace, allow_nan=False)
    data = json.dumps([binding, row, trace], separators=(',', ':')).encode()
    stream.write(hashlib.sha256(data).hexdigest().encode() + b' ' + data + b'\n')
    stream.flush()


def records(directory, binding, prior=None):
    """Only a torn final write can be discarded. Never modify earlier attempts."""
    index = 0
    if prior:
        from evaluation.protocols.joint_recovery import source_root
        _, suite, method = binding
        old = source_root(directory.parents[2])
        folder = packet.audit.safe(old, packet.cell(suite, method))
        files = {path.parent.name: packet.audit.sha(packet.audit.safe(folder, path.relative_to(folder)))
                 for path in folder.glob('attempt_*/private.jsonl')}
        require(not prior['complete'] and files == prior['journals'], 'Joint 002 journals changed')
        for pair in records(folder, [prior['protocol_identity'], suite, method]):
            index += 1
            yield pair
        require(index == prior['count'], 'Joint 002 prefix length changed')
    for path in sorted(directory.glob('attempt_*/private.jsonl')):
        with path.open('rb') as stream:
            for line in stream:
                if not line.endswith(b'\n'):
                    break
                checksum, data = line[:-1].split(b' ', 1)
                require(hashlib.sha256(data).hexdigest().encode() == checksum, 'Checkpoint hash mismatch')
                actual, row, trace = json.loads(data)
                require(actual == binding and trace['index'] == index and not row.get('error')
                        and row['generation']['token_ids'] == trace['generated_token_ids'],
                        'Wrong checkpoint identity, order or prediction')
                yield row, trace
                index += 1


def worker(path):
    from evaluation.runners import run_token_reduction_matrix as matrix
    from evaluation.protocols import image_pilot, local_scoring
    from evaluation.protocols.token_reduction_runtime import MeasuredGenerator
    path = Path(path)
    job, attempt = read(path), path.parent
    suite, method = job['suite'], job['method']
    frozen = read(attempt.parents[3] / 'protocol.json')
    optimized = 'retention' in frozen
    if optimized:
        from evaluation.protocols import postquant_videos
        require(frozen['policy'].get('optimized_prefill') is True
                and frozen['video_code'] == postquant_videos.sources(), 'Follow-up adapter source drift')
    require(job.get('prior') == packet.prior(frozen, suite, method)
            and frozen['code'] == packet.sources(followup=optimized) and packet.digest(frozen) == job['protocol_identity']
            and job['policy'] == frozen['policy'], 'Source or policy drift')
    packet.check_arm(job, frozen)
    matrix.source_check()
    population = job['policy']['image_pilot']['suites'][suite]
    source = matrix.source_samples(suite)
    require(image_pilot.identity(source) == population['source_identity'], 'Population drift')
    expected = [source[i] for i in population['indices']]
    binding = [job['protocol_identity'], suite, method]

    def check_row(index, row, trace):
        require(not row.get('error') and row.get('generation') and
                row['generation']['token_ids'] == trace['generated_token_ids'] and
                (tuple(row[k] for k in matrix.ID_FIELDS[suite]), row['gold']) == expected[index],
                'Unexpected question order, generation or inference error')
        packet.validate_job_trace(job, trace, index)

    saved = []
    telemetry = attempt / 'telemetry.jsonl'
    with telemetry.open('x') as out:
        for row, trace in records(attempt.parent, binding, job.get('prior')):
            check_row(len(saved), row, trace)
            saved.append(row)
            out.write(json.dumps(trace) + '\n')
    start = len(saved)
    print('Restored verified questions', start, 'of', len(expected), flush=True)
    select, finalize = image_pilot.select_rows, local_scoring.finalize_rows
    prepare, init = local_scoring.prepare_row, MeasuredGenerator.__init__
    validate = matrix.image_validation
    index = start

    def resume_generator(self, *args, **kwargs):
        init(self, *args, **kwargs)
        if optimized and method != 'baseline':
            from evaluation.protocols.retention_images import measured_once
            self.once = measured_once.__get__(self)
        self.index = start
        self.event('restored_prefix', completed=start)

    def remaining(args, rows):
        return select(args, rows)[start:]

    def merge(args, name, rows):
        rows[:0] = saved
        require(len(rows) == len(expected), 'Incomplete merged results')
        return finalize(args, name, rows)

    def validated(*args, **kwargs):
        result = validate(*args, **kwargs)
        result['metric'] = result['metric'].replace('__single_image_pilot', '__single_image_population').replace(
            '_single_image_pilot', '_single_image_population')
        result['scoring'].update(primary_metric=result['metric'],
                                 evaluation_population='full_supported_single_image_population')
        result.update(quality_pass=False, restored_rows=start)
        return result

    with ExitStack() as stack:
        traces = stack.enter_context(telemetry.open('rb'))
        traces.seek(0, 2)
        journal = stack.enter_context((attempt / 'private.jsonl').open('xb'))

        def persist(args, name, row):
            nonlocal index
            if row.get('error'):
                raise RuntimeError(f'Image failure on row {index}: {row["error"]}')
            row = prepare(args, name, row)
            trace = json.loads(traces.readline())
            trace.update(physical_gpu=int(job['gpu']), gpu_uuid_sha256=job['gpu_uuid_sha256'])
            check_row(index, row, trace)
            append_record(journal, binding, row, trace)
            index += 1
            return row

        # Isolate the full-image hooks to this process. Use the same native
        # suite scripts, scorer, generator and full-population validation.
        for obj, name, fn in [(MeasuredGenerator, '__init__', resume_generator),
                              (image_pilot, 'select_rows', remaining),
                              (local_scoring, 'prepare_row', persist),
                              (local_scoring, 'finalize_rows', merge),
                              (matrix, 'image_validation', validated),
                              (image_pilot, 'validate_execution', packet.validate_execution)]:
            stack.enter_context(patch.object(obj, name, fn))
        matrix.worker(path)
        require(index == len(expected), 'Incomplete checkpoint stream')


if __name__ == '__main__':
    worker(sys.argv[1])
