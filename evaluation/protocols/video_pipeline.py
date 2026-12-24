"""Shared video settings for new GRACE experiments. Historical protocols stay immutable."""
from dataclasses import dataclass
from pathlib import Path

from evaluation.protocols import postquant_images as p, video_trial as trial
from evaluation.protocols.postquant_images import require
from evaluation.protocols.video_trial_inputs import Execution, ordered, prepare
from experiments.video_inference_optimization import adaptive
from experiments.video_inference_optimization.adaptive_worker import route

DEFAULTS = Path(__file__).with_name('video_defaults.json')
CONTRACT = 'grace_video_pipeline_v1'
METHODS = (*trial.METHODS, *adaptive.TRANSFER)
PRESETS = tuple(adaptive.BY_NAME)


@dataclass(frozen=True)
class VideoPipeline:
    execution: Execution

    def __post_init__(self):
        cfg = self.execution
        require(type(cfg.features_device) is bool and type(cfg.ahead) is bool
                and type(cfg.threads) is int and cfg in adaptive.CONFIGS, 'Unsupported video settings')

    @property
    def name(self):
        return adaptive.label(self.execution)

    def receipt(self):
        return dict(contract=CONTRACT, preset=self.name, execution=self.execution.receipt(),
                    adapter_sha256=p.audit.sha(Path(__file__)),
                    runtime_sha256=p.digest(adaptive.source_map()))

    def run_suite(self, worker, method, requests, policy, consume, *, limit, retention,
                  fixed_tokens=None):
        """One suite per call. Keep decoding on the caller thread and drain before returning.

        worker is video_trial.load(frozen, method). Pass (case, rendered_row) pairs and
        consume(index, case, ids, trace, cpu_stages, wait_seconds) on the caller thread.
        The experiment supervisor supplies admission, time/memory guards and parity checks.
        """
        require(method in METHODS, 'Unsupported video method')
        decoder = route(method)
        require(type(retention) in (int, float) and retention == (1. if decoder == 'baseline' else .1),
                'Unsupported retention for this adapter. Use a matching versioned protocol.')
        require(type(limit) is int and 0 < limit <= 36*trial.GIB, 'Invalid allocation limit')
        require(fixed_tokens is None or type(fixed_tokens) is int and 1 <= fixed_tokens <= 256,
                'Invalid fixed decode length')
        model, audit, serial, producer = worker
        packed = method != 'baseline'
        require((audit['converted_modules'] == 196 and audit.get('exact_export_reconstruction') is True
                 and audit.get('integer_storage') == 'int8' and audit.get('activation_dtype') == 'BF16 only'
                 and audit.get('sidecar_sha256')) if packed else audit['runtime'] == 'BF16',
                'Expected the requested BF16 or packed W8 worker')
        cpu, gpu, ahead = adaptive.split(self.execution)
        requests = list(requests)
        require(len({case['suite'] for case, _ in requests}) <= 1, 'Reset the queue at suite boundaries')

        def build(i, pair, stop):
            case, row = pair
            value = prepare(producer if ahead else serial, row, policy, decoder, cpu, stop)
            trial.check_case(case, value[1])
            return value

        def deliver(i, pair, mode, value, wait):
            case, _ = pair
            before = audit['fused_calls']
            ids, trace = _generate(model, value[0].to('cuda:0'), decoder, policy['feature_reduction'],
                                   gpu, cap=fixed_tokens or 256, fixed=fixed_tokens is not None, limit=limit)
            calls = audit['fused_calls'] - before
            require(calls > 0 if packed else calls == 0, 'Packed execution mismatch')
            require(trace['trial_execution'] == gpu.receipt(), 'Unexpected model execution')
            trace.update(video_pipeline=self.execution.receipt(), video_method=method, packed_calls=calls)
            consume(i, case, ids, trace, value[2], wait)

        ordered(requests, build, deliver, ahead=ahead)


def _generate(model, inputs, decoder, policy, execution, *, cap, fixed, limit):
    # Keep configuration, initialization and offline evidence replay free of CUDA dependencies.
    from evaluation.protocols.video_trial_runtime import generate
    from evaluation.tests.check_video_trial import trace_identity
    ids, trace = generate(model, inputs, decoder, policy, execution, cap=cap, fixed=fixed, limit=limit)
    require(not fixed or ids.numel() == cap, 'Fixed-length decode incomplete')
    trace['trace_identity'] = trace_identity(decoder, trace, ids, execution,
                                             inputs['_video_adaptation']['temporal_groups'])
    return ids, trace


def resolve(preset=None):
    """Resolve once before creating the run protocol. Overrides never edit the defaults."""
    if preset is not None:
        require(preset in PRESETS, 'Unknown video preset')
        return VideoPipeline(adaptive.BY_NAME[preset])
    settings = p.read(DEFAULTS)
    require(isinstance(settings, dict) and set(settings) == {'features_device', 'threads', 'ahead'},
            'Expected features_device, threads and ahead in video_defaults.json')
    return VideoPipeline(Execution(**settings))


def restore(receipt):
    """Use the pinned settings even if the preferred configuration has since changed."""
    require(receipt['preset'] in PRESETS, 'Missing pinned preset')
    pipeline = resolve(receipt['preset'])
    require(p.digest(pipeline.receipt()) == p.digest(receipt), 'Video configuration or source drift')
    return pipeline
