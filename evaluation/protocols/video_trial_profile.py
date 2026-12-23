"""Keep CPU scopes and CUDA events distinct in the video trial's fixed diagnostic."""
import math

from evaluation.protocols.postquant_images import require


PREFIXES = ('trial.', 'aten::_scaled_dot_product', 'aten::_flash_attention',
            'aten::_efficient_attention', 'aten::cat', 'aten::repeat_interleave')


def summarize(rows):
    """Return the launchers' three metrics plus every contributing key_averages row."""
    require(isinstance(rows, dict) and set(rows) == {'cpu', 'cuda'}
            and all(isinstance(group, list) for group in rows.values())
            and any(rows.values()), 'Missing device-specific profiler rows')
    for device, group in rows.items():
        for row in group:
            require(isinstance(row, dict) and set(row) == {'calls', 'cpu_us', 'device_us', 'annotation', 'legacy'}
                    and type(row['calls']) is int and row['calls'] > 0
                    and all(type(row[k]) is bool for k in ('annotation', 'legacy'))
                    and all(type(row[k]) in (int, float) and 0 <= row[k] < math.inf
                            for k in ('cpu_us', 'device_us'))
                    and (device == 'cpu' or row['cpu_us'] == 0), 'Invalid profiler row')
    cpu, cuda = rows['cpu'], rows['cuda']
    # A CPU scope can already include its correlated GPU kernels. Never add
    # the two views of the same work or count CUDA annotations as host calls.
    return dict(calls=sum(r['calls'] for r in cpu or cuda),
                cpu_us=math.fsum(r['cpu_us'] for r in cpu),
                device_us=(math.fsum(r['device_us'] for r in cpu)
                           or math.fsum(r['device_us'] for r in cuda)),
                rows=rows)


def collect_operators(averages):
    from torch.autograd import DeviceType

    devices = {DeviceType.CPU: 'cpu', DeviceType.CUDA: 'cuda'}
    groups = {}
    for item in averages:
        if not item.key.startswith(PREFIXES):
            continue
        require(item.device_type in devices, 'Unexpected video profiler device')
        rows = groups.setdefault(item.key, dict(cpu=[], cuda=[]))
        rows[devices[item.device_type]].append(dict(
            calls=item.count, cpu_us=item.cpu_time_total, device_us=item.device_time_total,
            annotation=item.is_user_annotation, legacy=item.is_legacy))
    for rows in groups.values():
        for group in rows.values():
            group.sort(key=lambda r: (r['annotation'], r['legacy'], r['calls'], r['cpu_us'], r['device_us']))
    return {name: summarize(rows) for name, rows in groups.items()}
