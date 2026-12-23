"""Reproduce the EXP-020/021 review from the verified local bundle. CSV on stdout."""
from contextlib import redirect_stdout
import csv
import sys
from pathlib import Path

from experiments.video_inference_optimization import run_parallel
from evaluation.protocols.postquant_images import audit, read, require


BUNDLE = (Path(__file__).resolve().parents[2] / 'reports/video_inference_optimization'
          / 'video_opt_tail_20261221T020531Z_20261221T024644_612921Z')
MANIFEST_SHA256 = 'e4b4963c981628e97ec28c13a591a5fcdf7bcf237f03cbc2c47155f9075d09ac'


def paired_row(pair):
    """Positive time differences favor the candidate. Prefixes use consumer request time."""
    reference, candidate = pair['reference'], pair['candidate']
    a, b = reference['rows'], candidate['rows']
    require(len(a) == len(b) == 4, 'Expected the four ordered fixtures')
    saved = [x['request_seconds'] - y['request_seconds'] for x, y in zip(a, b, strict=True)]

    def prefix(rows, n):
        return sum(row['request_seconds'] for row in rows[:n])

    out = dict(reference_s=reference['seconds'], candidate_s=candidate['seconds'],
               speedup=reference['seconds'] / candidate['seconds'],
               saved_s=reference['seconds'] - candidate['seconds'],
               tempcompass_ratio=prefix(a, 2) / prefix(b, 2),
               first_three_ratio=prefix(a, 3) / prefix(b, 3),
               faster_requests=sum(x > 0 for x in saved))
    for name, value in zip(('tc0', 'tc21', 'mme14', 'mmmu172'), saved, strict=True):
        out[name + '_saved_s'] = value
    for field in ('wait_seconds', 'cpu_seconds', 'model_seconds', 'staging_seconds_before_decoder',
                  'ttft_seconds', 'serial_service_seconds'):
        label = field.replace('_seconds', '') + '_saved_s'
        out[label] = sum(x[field] - y[field] for x, y in zip(a, b, strict=True))
    for side, window in (('reference', reference), ('candidate', candidate)):
        out[side + '_questions_per_hour'] = len(window['rows']) * 3600 / window['seconds']
        for key in ('peak_allocated', 'peak_reserved'):
            out[side + '_' + key + '_gib'] = max(row[key] for row in window['rows']) / 2**30
    return out


def review():
    require(audit.sha(BUNDLE / 'manifest.json') == MANIFEST_SHA256, 'Unexpected review manifest')
    with redirect_stdout(sys.stderr):
        state = run_parallel.verify(BUNDLE)
    records, identities = [], {}
    for filename in state['files']:
        report = read(BUNDLE / filename)
        for method in ('baseline', 'fastv'):
            result = report[method]
            for check in result['checks']:
                diff = check['max_abs']
                require(all(v == 0 for v in diff['features'] + diff['logits']), 'Fixed tensors differ')
            for i, pair in enumerate(result['rounds'], 1):
                for window in pair.values():
                    ids = [row['identity'] for row in window['rows']]
                    require(identities.setdefault(method, ids) == ids, 'Cross-trial trace drift')
                    require(all(row['output_text_tokens'] == 2 for row in window['rows']),
                            'Natural output length changed')
                records.append(dict(candidate=report['protocol']['candidate'], method=method, round=i,
                                    **paired_row(pair)))
    return records


if __name__ == '__main__':
    rows = review()
    writer = csv.DictWriter(sys.stdout, fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)
