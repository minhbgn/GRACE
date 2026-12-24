"""CPU-only initialization for the native packed W8A16 versus BF16 video study."""
import argparse
import json
from pathlib import Path

from evaluation.protocols import postquant_images as p, video_pipeline as video, video_trial as trial
from evaluation.protocols.postquant_images import require
from experiments.video_inference_optimization import adaptive_audit

HERE = Path(__file__).resolve().parent
BUNDLE = (p.ROOT / 'reports/video_inference_optimization' /
          'video_adaptive_20261223T101816Z_20261223T125539_520071Z')
MANIFEST_SHA = '78ecd0e2cab7d07fae52f9336cd7aa565b112577c8245317d51166b892185871'
METHODS = ('baseline', 'unpruned_w8')


def plan(preset=None):
    require(p.audit.sha(BUNDLE/'manifest.json') == MANIFEST_SHA, 'EXP-022 manifest drift')
    evidence = adaptive_audit.verify(BUNDLE, emit=lambda *_: None)
    require(evidence['status'] == 'complete', 'Incomplete video validation')
    pipeline = video.resolve(preset)
    previous = evidence['plan']
    matched = all(evidence['winners'][m] == pipeline.name for m in METHODS)
    return dict(contract='grace_native_packed_w8_init_v1', initializer_sha256=p.audit.sha(Path(__file__)),
                exp022_manifest_sha256=MANIFEST_SHA, matches_exp022_selection=matched,
                video_pipeline=pipeline.receipt(), model_identities=previous['identities'],
                methods=list(METHODS), retention={m: 1. for m in METHODS}, pruning=False,
                order=[list(METHODS), list(reversed(METHODS))],
                models=dict(baseline='released_bf16', unpruned_w8='qat_w8'),
                w8_runtime='packed W8A16 Triton', converted_linears=196,
                video_controls={k: previous[k] for k in ('seed', 'batch', 'fps', 'max_visual_per_group',
                                                         'output_cap', 'attention', 'precision')},
                queues={k: previous['blocks'][k] for k in ('tempcompass', 'videomme', 'long')},
                scoring=False, answer_reuse=False, gpu_dispatch=False)


def initialize(name, preset=None):
    protocol = plan(preset)
    root = p.audit.safe(HERE, Path('outputs') / p.audit.component(name))
    root.mkdir(mode=0o700, parents=True, exist_ok=False)
    path = root/'init.json'
    trial.write(path, protocol)
    require(p.read(path) == protocol, 'Initialization receipt changed on disk')
    return path


def load(path):
    protocol = p.read(path)
    pipeline = video.restore(protocol['video_pipeline'])
    require(p.digest(protocol) == p.digest(plan(pipeline.name)), 'Speed-first protocol drift')
    return protocol, pipeline


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--name', help='Save a new initialization receipt. Omit to preview only.')
    parser.add_argument('--video-config', choices=video.PRESETS, help='One-run override')
    args = parser.parse_args()
    if args.name:
        path = initialize(args.name, args.video_config)
        protocol, pipeline = load(path)
        print('Created', path)
        print('Video settings', pipeline.name, pipeline.execution.receipt())
        print('Matches EXP-022 selection', protocol['matches_exp022_selection'])
        print('CPU initialization only. No inference or scoring launched.')
    else:
        print(json.dumps(plan(args.video_config), indent=2))


if __name__ == '__main__':
    main()
