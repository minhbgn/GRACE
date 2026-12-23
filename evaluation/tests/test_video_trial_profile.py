"""CPU-only regression checks for same-name host and device profiler rows."""
from types import SimpleNamespace
import unittest

from torch.autograd import DeviceType
from torch.autograd.profiler_util import EventList, FunctionEvent

from evaluation.audits.export_run_audit import curate
from evaluation.protocols.video_trial_profile import collect_operators, summarize


KEY = 'trial.DynamicLayer.update'


def average(device, calls, cpu, gpu, annotation=True):
    return SimpleNamespace(key=KEY, device_type=device, count=calls, cpu_time_total=cpu,
                           device_time_total=gpu, is_user_annotation=annotation, is_legacy=False)


class OperatorProfiles(unittest.TestCase):
    def test_torch_key_averages_with_same_name_on_two_devices(self):
        # Exercise PyTorch's real aggregation without allocating a CUDA tensor.
        cpu = FunctionEvent(1, KEY, 1, 0, 130, stack=[], use_device='cuda',
                            device_type=DeviceType.CPU, is_user_annotation=True)
        cpu.append_kernel('synthetic', 0, 50)
        gpu = FunctionEvent(2, KEY, 1, 0, 60, stack=[], use_device='cuda',
                            device_type=DeviceType.CUDA, is_user_annotation=True)
        events = EventList([cpu, gpu], use_device='cuda')
        events._build_tree()
        averages = events.key_averages()
        op = collect_operators(averages)[KEY]
        self.assertEqual(op, collect_operators(reversed(averages))[KEY])
        self.assertEqual((op['calls'], op['cpu_us'], op['device_us']), (1, 130, 50))
        self.assertEqual(op['rows']['cuda'][0]['device_us'], 60)
        self.assertEqual(op['rows']['cpu'][0]['cpu_us'], 130)
        self.assertEqual(curate(op), op)

    def test_device_fallback_and_separate_counts(self):
        cpu = average(DeviceType.CPU, 94, 3200., 0.)
        gpu = average(DeviceType.CUDA, 100, 0, 5113.823)
        op = collect_operators([gpu, cpu])[KEY]
        self.assertEqual(op, collect_operators([cpu, gpu])[KEY])
        self.assertEqual((op['calls'], op['cpu_us'], op['device_us']), (94, 3200., 5113.823))
        self.assertEqual(op['rows']['cuda'][0]['calls'], 100)
        only = collect_operators([gpu])[KEY]
        self.assertEqual((only['calls'], only['cpu_us'], only['device_us']), (100, 0, 5113.823))
        self.assertEqual(only['rows']['cpu'], [])
        self.assertEqual(collect_operators([cpu])[KEY]['device_us'], 0)

    def test_multiple_rows_on_one_device_and_invalid_data(self):
        a = average(DeviceType.CPU, 5, 4., 1.)
        b = average(DeviceType.CPU, 6, 3., 2., False)
        op = collect_operators([a, b])[KEY]
        self.assertEqual(op, collect_operators([b, a])[KEY])
        self.assertEqual(len(op['rows']['cpu']), 2)
        self.assertEqual((op['calls'], op['cpu_us'], op['device_us']), (11, 7., 3.))
        for bad in (None, {}, dict(cpu=[], cuda=[])):
            with self.assertRaises(ValueError):
                summarize(bad)
        for bad in (average(DeviceType.CPU, 0, 4., 0.), average(DeviceType.CUDA, 1, 1., 2.),
                    average(DeviceType.CPU, 1, -1., 0.), average(DeviceType.CPU, 1, float('nan'), 0.),
                    average(DeviceType.CUDA, 1, 0., float('inf'))):
            with self.assertRaises(ValueError):
                collect_operators([bad])
