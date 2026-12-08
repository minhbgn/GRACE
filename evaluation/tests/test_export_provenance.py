"""CPU file fixtures for strict initialization checks across asset relocation."""
import hashlib
import json
import os
from pathlib import Path
import struct
import sys
import tempfile
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from evaluation.paths import TrainingExperiment
from constrained_experiment import validate_export


class ExportProvenanceTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix='initialization relocation ')
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.student = self.root / 'new account/models/released BF16'
        self.export = self.root / 'new account/models/qat W8'
        self.old = self.root / 'old account/models/released BF16'
        for directory in (self.student, self.export):
            directory.mkdir(parents=True)
            self.write(directory / 'config.json', dict(model_type='qwen3_vl',
                qat=dict(bits=8, group_size=128, num_replaced=196), qat_lora=dict(merged=True)))
            for name in ('tokenizer.json', 'tokenizer_config.json', 'processor_config.json'):
                self.write(directory / name, {})
            header = json.dumps({'linear.weight': dict(dtype='BF16', shape=[1], data_offsets=[0, 2])}).encode()
            (directory / 'model.safetensors').write_bytes(struct.pack('<Q', len(header)) + header + b'\x00\x00')
        self.expected = hashlib.sha256((self.student / 'model.safetensors').read_bytes()).hexdigest()
        self.config = dict(max_steps=256, qat_bits=8, model_path=str(self.old),
            student_weights_sha256=self.expected)
        self.write(self.export / 'run_summary.json', dict(complete=True, profile=False, global_step=256))
        (self.export / 'EXPORT_COMPLETE').write_text('fixture')
        self.save_recipe()

    def write(self, path, value):
        path.write_text(json.dumps(value))

    def save_recipe(self):
        self.write(self.export / 'launch_recipe.json', {'comparison': {'config': self.config}})

    def validate(self, **kwargs):
        return validate_export(self.export, bits=8, student=self.student,
            expected_steps=256, expected_student_sha256=self.expected, **kwargs)

    def test_relocated_identity_requires_real_hash_and_preserves_saved_evidence(self):
        before = {p: p.read_bytes() for p in self.root.rglob('*') if p.is_file()}
        result = self.validate()['initialization']
        self.assertTrue(result['relocated'])
        self.assertEqual(result['recorded_path'], str(self.old))
        self.assertEqual(result['current_path'], str(self.student))
        self.assertEqual(result['verified_current_weights_sha256'], self.expected)
        self.assertEqual(before, {p: p.read_bytes() for p in self.root.rglob('*') if p.is_file()})
        self.assertFalse(self.old.exists())

    def test_matching_path_still_rejects_wrong_recorded_hash(self):
        self.config['model_path'] = str(self.student)
        self.save_recipe()
        self.assertFalse(self.validate()['initialization']['relocated'])
        self.config['student_weights_sha256'] = '0' * 64
        self.save_recipe()
        with self.assertRaisesRegex(ValueError, 'released-student provenance'):
            self.validate()

    def test_relocated_wrong_or_missing_recorded_hash_is_rejected(self):
        for bad in (None, '0' * 64):
            self.config['student_weights_sha256'] = bad
            self.save_recipe()
            with self.assertRaisesRegex(ValueError, 'released-student provenance'):
                self.validate()

    def test_same_basename_with_wrong_current_weights_is_rejected(self):
        (self.student / 'model.safetensors').write_bytes(b'different checkpoint')
        with self.assertRaisesRegex(ValueError, 'initialization weights SHA256'):
            self.validate()

    def test_missing_current_initialization_is_not_accepted_from_recipe_alone(self):
        (self.student / 'model.safetensors').rename(self.student / 'unavailable.fixture')
        with self.assertRaisesRegex(ValueError, 'missing pinned initialization weights'):
            self.validate()

    def test_unpinned_path_mismatch_remains_strict(self):
        with self.assertRaisesRegex(ValueError, 'relocation requires a pinned student SHA256'):
            validate_export(self.export, bits=8, student=self.student)

    def test_all_other_export_guards_remain_active(self):
        for file, value, message in (
            ('run_summary.json', dict(complete=True, profile=True, global_step=256), 'full-training export'),
            ('run_summary.json', dict(complete=True, profile=False, global_step=255), 'update count'),
            ('config.json', dict(model_type='qwen3_vl', qat=dict(bits=4)), 'bit width'),
            ('config.json', dict(model_type='qwen3_vl', qat=dict(bits=8, group_size=64),
                                 qat_lora=dict(merged=True)), 'merged G128'),
            ('config.json', dict(model_type='qwen3_vl', qat=dict(bits=8, group_size=128, num_replaced=0),
                                 qat_lora=dict(merged=True)), 'No quantized modules')):
            path = self.export / file
            original = path.read_bytes()
            try:
                self.write(path, value)
                with self.assertRaisesRegex(ValueError, message):
                    self.validate()
            finally:
                path.write_bytes(original)

    def test_experiment_api_propagates_pinned_identity_and_returns_receipt(self):
        config = self.root / 'experiment.json'
        self.write(config, dict(schema=1, student='released', teacher='released', bit_widths=[8],
            comparisons=[], models=dict(released=dict(path=str(self.student), weights_sha256=self.expected),
                qat_w8=dict(path=str(self.export), bits=8, expected_steps=256))))
        with patch.dict(os.environ, {}, clear=True):
            result = TrainingExperiment(config).validate_export('qat_w8')
        self.assertEqual(result['initialization']['verified_current_weights_sha256'], self.expected)


if __name__ == '__main__':
    unittest.main()
