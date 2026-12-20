"""CPU-only preparation and ordered one-ahead scheduling for the video pilot."""
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass, replace
from hashlib import sha256
from threading import Event
from time import perf_counter

from evaluation.protocols.postquant_images import digest, require
from evaluation.protocols.video_memory_runtime import (
    HostVideoInputs, adaptive_video_geometry, adaptive_video_inputs,
)
from evaluation.protocols.video_protocol import (
    input_counts, local_video, prompt_text, sampling,
)


@dataclass(frozen=True)
class Execution:
    ahead: bool = False
    readers: int = 2
    threads: int = 1
    indexed: int = 1
    resize: int = 1
    pooled_device: bool = False
    features_device: bool = False
    boundary_device: bool = False
    chunk: int = 512
    groups: int = 1
    append_kv: bool = False
    reuse_mask: bool = False

    def receipt(self):
        return asdict(self)


REFERENCE = Execution()
# Named, single-variable comparisons. The CLI never runs a sweep.
CANDIDATES = {
    'lookahead': replace(REFERENCE, ahead=True),
    'reader': replace(REFERENCE, readers=1),
    'vision-buffers': replace(REFERENCE, pooled_device=True),
    'features': replace(REFERENCE, features_device=True),
    'boundary': replace(REFERENCE, boundary_device=True),
    'append-kv': replace(REFERENCE, append_kv=True),
    'mask': replace(REFERENCE, reuse_mask=True),
    **{f'threads-{n}': replace(REFERENCE, threads=n) for n in (2, 4)},
    **{f'indexed-{n}': replace(REFERENCE, indexed=n) for n in (2, 4)},
    **{f'resize-{n}': replace(REFERENCE, resize=n) for n in (2, 4)},
    **{f'prefill-{n}': replace(REFERENCE, chunk=n) for n in (1024, 2048)},
    **{f'vision-{n}': replace(REFERENCE, groups=n) for n in (2, 4, 8)},
}


def ordered(requests, prepare, consume, *, ahead, journal=None, first=0, profile_samples=3):
    """Only prepare(index, request, stop) can run off-thread. Commit in order.

    Saved and imported prefixes are immutable for the duration of this call.
    Resolve at most one subsequent request before committing the current one.
    """
    saved = len(journal.saved) if journal else 0
    imports = journal.imported if journal else ()
    stop = Event()
    pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix='video-cpu') if ahead else None
    iterator = enumerate(requests, first)

    def schedule():
        entry = next(iterator, None)
        if entry is None:
            return None
        i, request = entry
        mode = 'fresh'
        if i < saved:
            mode = 'restored'
        elif i < len(imports):
            mode = ('profile' if i < profile_samples and
                    not imports[i][1]['fixed_output_profile_records'] else 'imported')
        future = pool.submit(prepare, i, request, stop) if pool and mode in ('fresh', 'profile') else None
        return i, request, mode, future

    pending = None
    try:
        pending = schedule()
        while pending is not None:
            i, request, mode, future = pending
            start = perf_counter()
            value = None
            if mode in ('fresh', 'profile'):
                value = future.result() if future else prepare(i, request, stop)
            wait = perf_counter() - start
            # Drop the previous future's reference before starting the next preparation.
            pending = None
            del future
            if ahead:
                pending = schedule()
            if mode in ('restored', 'imported'):
                pair = journal.saved[i] if mode == 'restored' else journal.reuse(i)
                consume(i, request, mode, pair, 0.)
            else:
                if mode == 'profile':
                    require(digest(value[1]) == imports[i][1]['sampling_identity'], 'Imported sampling drift')
                consume(i, request, mode, value, wait)
            del value
            if not ahead:
                pending = schedule()
    finally:
        stop.set()
        if pool:
            pool.shutdown(wait=True, cancel_futures=True)


def tensor_receipt(tensor):
    import torch
    require(tensor.device.type == 'cpu', 'CPU comparison received a device tensor')
    h = sha256()
    # Avoid a full extra copy of the flattened video.
    for part in tensor.detach().reshape(-1).split(2**20):
        h.update(part.contiguous().view(torch.uint8).numpy())
    return [str(tensor.dtype), list(tensor.shape), h.hexdigest()]


class InputWitness:
    """Record what actually entered the processor, also on the frozen builder."""
    def __init__(self, processor):
        self.processor = processor
        self.receipt = {}

    def __getattr__(self, key):
        return getattr(self.processor, key)

    def __call__(self, **kwargs):
        meta = kwargs['videos_kwargs']['video_metadata'][0]
        indices = list(meta.frames_indices)
        times = self._calculate_timestamps(indices.copy(), meta.fps, self.video_processor.temporal_patch_size)
        self.receipt.update(frames=digest(indices), timestamps=digest(list(map(float, times))),
                            prompt=digest(kwargs['text']), resized=tensor_receipt(kwargs['videos'][0]),
                            size=dict(self.video_processor.size))
        return self.processor(**kwargs)


def check_stop(stop):
    if stop.is_set():
        raise InterruptedError('Video preparation cancelled')


def build(processor, row, path, policy, method, ratio, config, times, stop):
    import decord
    import torch
    import torch.nn.functional as F
    from transformers.video_utils import VideoMetadata

    def open_reader():
        return decord.VideoReader(path, ctx=decord.cpu(0), num_threads=config.threads)

    start = perf_counter()
    reader = open_reader()
    total, fps = len(reader), float(reader.get_avg_fps())
    height, width = reader[0].shape[:2]
    indices = sampling(total, fps, policy['video_fps'])
    raw = dict(source_frames=total, source_fps=fps, source_height=height, source_width=width,
               duration_seconds=total / fps, frame_indices=indices, sampled_frames=len(indices))
    if config.readers == 2:
        del reader
    times['probe'] = perf_counter() - start
    start = perf_counter()
    meta, adaptation = adaptive_video_geometry(processor, row, raw, policy, method, ratio, 131072)
    times['geometry'] = perf_counter() - start
    start = perf_counter()
    if config.readers == 2:
        reader = open_reader()
    times['reopen'] = perf_counter() - start
    times['decode'] = times['resize'] = 0.
    size = (meta['height'], meta['width'])
    frames = []
    batch = max(config.indexed, config.resize)
    for offset in range(0, len(indices), batch):
        check_stop(stop)
        ids = indices[offset:offset + batch]
        start = perf_counter()
        if config.indexed > 1:
            data = torch.from_numpy(reader.get_batch(ids).asnumpy()).permute(0, 3, 1, 2)
        else:
            data = [torch.from_numpy(reader[i].asnumpy()).permute(2, 0, 1) for i in ids]
        times['decode'] += perf_counter() - start
        start = perf_counter()
        for pos in range(0, len(ids), config.resize):
            part = data[pos:pos + config.resize]
            if tuple(part[0].shape[-2:]) != size:
                x = part[0][None] if len(part) == 1 else torch.stack(list(part))
                part = F.interpolate(x.float(), size=size, mode='bicubic', align_corners=False,
                                     antialias=True).clamp(0, 255).round().to(torch.uint8)
            frames.extend(part)
        times['resize'] += perf_counter() - start
    del reader
    check_stop(stop)
    start = perf_counter()
    video = torch.stack(frames)
    del frames
    times['stack'] = perf_counter() - start
    start = perf_counter()
    metadata = VideoMetadata(total_num_frames=total, fps=fps, frames_indices=list(indices))
    processor.video_processor.size = {'shortest_edge': 1, 'longest_edge': meta['total_pixels'] + 1}
    inputs = processor(text=[prompt_text(processor, row)], videos=[video],
                       videos_kwargs=dict(do_sample_frames=False, do_resize=False, video_metadata=[metadata]),
                       padding=False, truncation=False, return_tensors='pt')
    ids = inputs['input_ids'][0]
    visual = int((ids == processor.video_token_id).sum())
    counts = dict(input_visual_tokens=visual, input_text_tokens=len(ids) - visual, input_tokens=len(ids))
    require(inputs['video_grid_thw'].tolist() == [meta['grid']] and
            counts == input_counts(processor, row, meta) and len(ids) + policy['max_new_tokens'] <= 131072,
            'Grid, token count or output reserve drift')
    inputs['_baseline_visual_tokens'] = adaptation['adaptive_baseline_visual_tokens']
    inputs['_video_adaptation'] = adaptation
    times['processor'] = perf_counter() - start
    return HostVideoInputs(inputs), meta


def prepare(processor, row, policy, method, config, stop, *, witness=False, instrument=False):
    import torch
    require(config == REFERENCE or config in CANDIDATES.values(), 'Unbound execution')
    require(policy['video_fps'] == 2 and policy['max_new_tokens'] == 256, 'Video policy drift')
    ratio = 1. if method == 'baseline' else .1
    check_stop(stop)
    if witness:
        processor = InputWitness(processor)
    start = perf_counter()
    with torch.inference_mode(), local_video(row['asset']) as path:
        times = dict(media=perf_counter() - start)
        if witness:
            from evaluation.audits.export_run_audit import sha
            from pathlib import Path
            processor.receipt['media'] = sha(Path(path))
        check_stop(stop)
        if instrument or (config.readers, config.threads, config.indexed, config.resize) != (2, 1, 1, 1):
            inputs, meta = build(processor, row, path, policy, method, ratio, config, times, stop)
        else:
            inputs, meta = adaptive_video_inputs(processor, row, path, policy, method, ratio, 131072)
    times['total'] = perf_counter() - start
    check_stop(stop)
    require(all(not torch.is_tensor(x) or x.device.type == 'cpu' for x in inputs.values()), 'Producer used CUDA')
    receipt = None
    if witness:
        receipt = dict(processor.receipt, sampling=digest(meta), tensors={
            k: tensor_receipt(v) if torch.is_tensor(v) else digest(v) for k, v in inputs.items()})
    return inputs, meta, times, receipt
