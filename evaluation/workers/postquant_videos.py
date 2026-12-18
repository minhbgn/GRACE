"""Server-only video worker with the same append-only recovery protocol as images."""
from functools import partial
from pathlib import Path
import sys

if __package__ in (None, ''):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from evaluation.protocols import postquant_images as p, postquant_videos as v
from evaluation.workers.postquant_images import append_record, records


class Journal:
    def __init__(self, attempt, job, stream, imported=()):
        self.job, self.stream = job, stream
        self.binding = [job['protocol_identity'], job['suite'], job['method']]
        self.controls = list(v.job_controls(job))
        self.imported = imported
        self.saved = []
        for row,trace in records(attempt.parent,self.binding,job.get('prior')):
            self.check(row,trace,len(self.saved))
            self.saved.append((row['raw'],trace))
        self.index = len(self.saved)

    def check(self,row,trace,i):
        p.require(i < len(self.controls) and isinstance(row['raw'],str)
                  and v.sampling(row['sampling']) == self.controls[i]['baseline_sampling_identity']
                  and p.digest(row['sampling']) == trace['sampling_identity']
                  and len(trace['generated_token_ids']) == trace['output_text_tokens'],
                  'Restored video row or sampling mismatch')
        if self.imported:
            from evaluation.runners.reuse_video_r010 import check_import
            check_import(self.imported, i, row, trace)
        v.validate_job_trace(self.job,trace,self.controls[i])

    def persist(self,raw,trace,meta):
        if self.index >= len(self.imported):
            trace.update(physical_gpu=int(self.job['gpu']),gpu_uuid_sha256=self.job['gpu_uuid_sha256'])
        row = dict(raw=raw,sampling=meta,generation=dict(token_ids=trace['generated_token_ids']))
        self.check(row,trace,self.index)
        append_record(self.stream,self.binding,row,trace)
        self.index += 1

    def reuse(self, index, *, profile=None):
        """Append a verified source prediction once, preserving its original GPU and timing."""
        p.require(index == self.index, 'Unexpected import order')
        row, scored = self.imported[index]
        trace = dict(scored)
        if profile is not None:
            meta, seconds, records, elapsed = profile
            p.require(index < 3 and not scored['fixed_output_profile_records']
                      and p.digest(meta) == scored['sampling_identity'], 'New profile input differs from import')
            trace.update(fixed_output_profile_seconds=seconds, fixed_output_profile_records=records,
                         separate_profile_seconds=elapsed, profile_physical_gpu=int(self.job['gpu']),
                         profile_gpu_uuid_sha256=self.job['gpu_uuid_sha256'])
        self.persist(row['raw'], trace, row['sampling'])
        return row['raw'], trace

    def validate(self,job,rows,layers):
        p.require(job == self.job and layers == 28 and self.index == len(rows) == len(self.controls),
                  'Missing video checkpoint coverage')


def worker(path):
    from evaluation.protocols import postquant_video_worker as w
    from evaluation.protocols.evaluation_progress import ProgressLog
    from evaluation.protocols.video_reducers import measured_video
    path = Path(path)
    job, attempt = p.read(path),path.parent
    frozen = p.read(attempt.parents[3]/'protocol.json')
    suite = job['suite']
    p.require(job.get('prior') == p.prior(frozen, suite, job['method'])
              and p.sources(followup='retention' in frozen) == frozen['code'] and v.sources() == frozen['video_code']
              and job['protocol_identity'] == p.digest(frozen) and job['policy'] == frozen['policy']
              and job['video_manifest'] == frozen['videos'][suite]
              and job['video_prompt_hashes'] == frozen['video_prompt_hashes'][suite], 'Video source or job drift')
    p.check_arm(job, frozen)
    imported = []
    if 'video_reuse' in frozen:
        from evaluation.runners.reuse_video_r010 import imported_rows
        imported = imported_rows(attempt.parents[4], frozen, suite, job['method'])
    w.configure_tasks().source_check()
    if job['method'] in ('baseline','fastv'):
        measure = partial(w.measured_once, retention=job['retention'])
    else:
        measure = partial(measured_video, policy=job['policy']['feature_reduction'], retention=job['retention'])
    with ProgressLog(attempt,total=len(job['video_manifest']['selected']),suite=suite,method=job['method']) as log:
        with (attempt/'private.jsonl').open('xb') as stream:
            journal = Journal(attempt,job,stream,imported)
            w.video_worker(path,log,measure=measure,validate=journal.validate,journal=journal)


if __name__ == '__main__':
    worker(sys.argv[1])
