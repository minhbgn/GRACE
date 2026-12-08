"""CPU-only checks for checkpoint selection and non-overwriting relocation."""
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest
from unittest.mock import patch

from evaluation.paths import EvaluationExperiment, GRACE_ROOT, TrainingExperiment, W8_EXPERIMENT, W8_MODELS


class ModelMappingTests(unittest.TestCase):
    def test_both_live_configs_select_new_w8_paths_only(self):
        with patch.dict(os.environ, {}, clear=True):
            for filename in ('experiment.json', 'evaluation.json'):
                original = TrainingExperiment(W8_EXPERIMENT / filename)
                current = EvaluationExperiment(W8_EXPERIMENT / filename)
                for name in original.paths:
                    expected = ((GRACE_ROOT / 'models' / W8_MODELS[name][0]).resolve()
                                if name in W8_MODELS else original.paths[name])
                    self.assertEqual(current.paths[name], expected)

    def test_old_controls_and_explicit_experiment_root_keep_their_paths(self):
        old = GRACE_ROOT / 'experiments/released_bf16_init_32k_b128_p100352_t2048_seed42/experiment.json'
        with patch.dict(os.environ, {}, clear=True):
            self.assertEqual(EvaluationExperiment(old).paths, TrainingExperiment(old).paths)
        with patch.dict(os.environ, {'EXPERIMENT_DIR': '/tmp/custom experiment'}, clear=True):
            config = W8_EXPERIMENT / 'evaluation.json'
            self.assertEqual(EvaluationExperiment(config).paths, TrainingExperiment(config).paths)

    def test_explicit_w8_asset_overrides(self):
        with patch.dict(os.environ, {'QAT_W8_MODEL_DIR': '/tmp/custom qat',
                                     'GRACE_W8_MODEL_DIR': '/tmp/custom grace'}, clear=True):
            current = EvaluationExperiment(W8_EXPERIMENT / 'evaluation.json')
            self.assertEqual(current.paths['qat_w8'], Path('/tmp/custom qat'))
            self.assertEqual(current.paths['grace_w8'], Path('/tmp/custom grace'))


class RelocationScriptTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix='w8 relocation ')
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name) / 'GRACE with spaces'
        self.script = self.root / 'evaluation/data_tools/relocate_w8_models.sh'
        self.script.parent.mkdir(parents=True)
        shutil.copyfile(GRACE_ROOT / 'evaluation/data_tools/relocate_w8_models.sh', self.script)
        self.sources, self.destinations = [], []
        for method, directory in (('qat', W8_MODELS['qat_w8'][0]), ('grace', W8_MODELS['grace_w8'][0])):
            source = self.root / 'experiments' / W8_EXPERIMENT.name / 'w8g128/runs' / method
            source.mkdir(parents=True)
            files = {
                'config.json': {'model_type': 'qwen3_vl', 'qat': {'bits': 8}, 'qat_lora': {'merged': True}},
                'run_summary.json': {'complete': True, 'profile': False, 'global_step': 256},
                'launch_recipe.json': {'method': method},
                'tokenizer.json': {}, 'tokenizer_config.json': {}, 'processor_config.json': {},
            }
            for name, value in files.items():
                (source / name).write_text(json.dumps(value))
            (source / 'EXPORT_COMPLETE').touch()
            (source / 'model.safetensors').write_bytes(b'fixture bytes, never loaded')
            (source / 'checkpoint-256').mkdir()
            (source / 'checkpoint-256/optimizer.bin').write_bytes(b'preserve training state')
            self.sources.append(source)
            self.destinations.append(self.root / 'models' / directory)

    def run_script(self, *arguments, success=True):
        result = subprocess.run(['bash', str(self.script), *arguments], cwd='/tmp',
                                capture_output=True, text=True, timeout=30)
        self.assertEqual(result.returncode == 0, success, result.stdout + result.stderr)
        return result

    def test_preview_then_move_preserves_every_file_and_rerun_is_safe(self):
        snapshots = [{str(p.relative_to(src)): p.read_bytes() for p in src.rglob('*') if p.is_file()}
                     for src in self.sources]
        self.run_script()
        self.assertTrue(all(src.exists() for src in self.sources))
        self.assertFalse((self.root / 'models').exists())
        self.run_script('--apply')
        self.assertFalse(any(src.exists() for src in self.sources))
        for dst, expected in zip(self.destinations, snapshots):
            self.assertEqual({str(p.relative_to(dst)): p.read_bytes() for p in dst.rglob('*') if p.is_file()}, expected)
        self.run_script('--apply')

    def test_existing_destination_is_preserved_and_neither_source_moves(self):
        self.destinations[1].mkdir(parents=True)
        sentinel = self.destinations[1] / 'important.txt'
        sentinel.write_text('existing user data')
        self.run_script('--apply', success=False)
        self.assertTrue(all(src.exists() for src in self.sources))
        self.assertFalse(self.destinations[0].exists())
        self.assertEqual(sentinel.read_text(), 'existing user data')

    def test_missing_second_source_fails_before_first_move(self):
        self.sources[1].rename(self.sources[1].with_name('elsewhere'))
        self.run_script('--apply', success=False)
        self.assertTrue(self.sources[0].exists())
        self.assertFalse(self.destinations[0].exists())

    def test_wrong_bit_width_fails_before_first_move(self):
        config = self.sources[1] / 'config.json'
        value = json.loads(config.read_text())
        value['qat']['bits'] = 4
        config.write_text(json.dumps(value))
        self.run_script('--apply', success=False)
        self.assertTrue(all(src.exists() for src in self.sources))

    def test_source_overrides_from_another_working_directory(self):
        moved = []
        for src in self.sources:
            alternative = self.root / ('external ' + src.name)
            src.rename(alternative)
            moved.append(str(alternative))
        self.run_script('--apply', '--qat-source', moved[0], '--grace-source', moved[1])
        self.assertTrue(all(dst.is_dir() for dst in self.destinations))


if __name__ == '__main__':
    unittest.main()
