"""Package-repair policy tests with all installations and imports mocked."""
import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace
import tempfile
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[2]
SPEC = importlib.util.spec_from_file_location('migration_repair', ROOT / 'evaluation/data_tools/repair_migrated_packages.py')
repair = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(repair)


class RepairTests(unittest.TestCase):
    def test_core_list_comes_from_actual_runner_and_includes_reported_failures(self):
        names = repair.runner_packages(ROOT)
        self.assertTrue({'datasets', 'lmms-eval', 'qwen-vl-utils'}.issubset(names))
        self.assertEqual(repair.normalize('Qwen_VL.Utils'), 'qwen-vl-utils')

    def test_pinned_versions_and_unknown_name_policy(self):
        pins = repair.pins_from(ROOT / 'requirements.txt')
        self.assertEqual(pins['datasets'], '4.8.5')
        command, origin = repair.repair_command('datasets', ROOT, pins)
        self.assertIn('--no-deps', command)
        self.assertEqual(command[-1], 'datasets==4.8.5')
        self.assertIn('snapshot', origin)
        with self.assertRaisesRegex(ValueError, 'unpinned'):
            repair.repair_command('unknown-project', ROOT, pins)

    def test_recovered_or_gate_version_wins_over_upstream_snapshot(self):
        pins = {'datasets': '4.8.5', 'torch': '2.5.1'}
        command, _ = repair.repair_command('datasets', ROOT, pins, {'version': '3.6.0'})
        self.assertEqual(command[-1], 'datasets==3.6.0')
        command, _ = repair.repair_command('torch', ROOT, pins, gate_versions={'torch': '2.5.1+cu121'})
        self.assertIn('https://download.pytorch.org/whl/cu121', command)
        with self.assertRaisesRegex(ValueError, 'build identity'):
            repair.repair_command('torch', ROOT, pins)

    def test_qwen_registration_uses_existing_local_source(self):
        command, origin = repair.repair_command('qwen-vl-utils', ROOT, {'qwen-vl-utils': '0.0.14'})
        self.assertEqual(command[-2:], ['-e', str(ROOT / 'qwen-vl-utils')])
        self.assertIn('local', origin)
        with self.assertRaisesRegex(ValueError, 'version differs'):
            repair.repair_command('qwen-vl-utils', ROOT, {'qwen-vl-utils': 'unapproved-version'})

    def test_stale_editable_account_path_is_detected_without_changing_wheels(self):
        for info, expected in (
            ({'url': 'file:///old%20account/source', 'dir_info': {'editable': True}}, True),
            ({'url': ROOT.as_uri(), 'dir_info': {'editable': True}}, False),
            ({'url': 'file:///old/source', 'dir_info': {'editable': False}}, False)):
            distribution = SimpleNamespace(read_text=lambda filename: json.dumps(info))
            with patch.object(repair.md, 'distribution', return_value=distribution):
                self.assertEqual(repair.stale_editable('fixture', ROOT), expected)

    def test_harness_must_be_clean_pinned_checkout(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            source = root / repair.LOCAL['lmms-eval']
            source.mkdir(parents=True)
            (source / 'pyproject.toml').write_text('[project]\nversion="0.7.1"\n')
            with patch.object(repair.subprocess, 'check_output', side_effect=[repair.HARNESS_COMMIT, '']):
                command, _ = repair.repair_command('lmms-eval', root, {'lmms-eval': '0.7.1'})
                self.assertEqual(command[-1], str(source))
            for responses in (['wrong', ''], [repair.HARNESS_COMMIT, ' M file']):
                with patch.object(repair.subprocess, 'check_output', side_effect=responses):
                    with self.assertRaisesRegex(ValueError, 'clean pinned'):
                        repair.repair_command('lmms-eval', root, {'lmms-eval': '0.7.1'})
        with self.assertRaisesRegex(ValueError, 'Missing local'):
            repair.repair_command('lmms-eval', Path('/nonexistent-fixture'), {})

    def exercise(self, *, check=False, failed_install=False, missing_import=None):
        installed = {'datasets': 'existing-version', 'numpy': '1.0'}
        commands = []
        def fake_install(command, **kwargs):
            commands.append(command)
            if not failed_install:
                name, value = command[-1].split('==')
                installed[name] = value
            return SimpleNamespace(returncode=1 if failed_install else 0)
        def fake_probe(module, *args):
            if module == 'datasets' and missing_import and 'xxhash' not in installed:
                return dict(ok=False, error_type='ModuleNotFoundError', missing_module='xxhash', error='missing')
            return dict(ok=True, version='', path='/fixture')
        with tempfile.TemporaryDirectory() as temp:
            output = Path(temp)
            args = SimpleNamespace(check=check, all_requirements=False, gate=None, output=output,
                install_timeout=10, import_timeout=5)
            with patch.object(repair, 'runner_packages', return_value=['datasets', 'missing-a', 'missing-b']), \
                    patch.object(repair, 'EXTRA', ()), \
                    patch.object(repair, 'pins_from', return_value={'missing-a': '1.0', 'missing-b': '2.0', 'xxhash': '3.0'}), \
                    patch.object(repair, 'versions', side_effect=lambda: dict(installed)), \
                    patch.object(repair, 'version', side_effect=lambda name: installed.get(name)), \
                    patch.object(repair, 'probe', side_effect=fake_probe), \
                    patch.object(repair.subprocess, 'run', side_effect=fake_install):
                result = repair.run(args)
            report = json.loads((output / 'report.json').read_text())
        self.assertEqual(installed['datasets'], 'existing-version')
        return result, report, commands

    def test_repairs_all_missing_packages_and_preserves_registered_versions(self):
        result, report, commands = self.exercise()
        self.assertEqual(result, 0)
        self.assertEqual(len(commands), 2)
        self.assertEqual(report['changed_existing_versions'], {})
        self.assertEqual(report['missing_metadata'], [])

    def test_check_mode_never_installs(self):
        result, report, commands = self.exercise(check=True)
        self.assertEqual(result, 1)
        self.assertEqual(commands, [])
        self.assertEqual(len(report['actions']), 2)
        self.assertTrue(all(a['status'] == 'planned' for a in report['actions']))

    def test_failed_install_does_not_hide_other_missing_packages_or_retry_forever(self):
        result, report, commands = self.exercise(failed_install=True)
        self.assertEqual(result, 1)
        self.assertEqual(len(commands), 2)
        self.assertEqual(set(report['missing_metadata']), {'missing-a', 'missing-b'})
        self.assertEqual(len(report['errors']), 2)

    def test_import_triggered_transitive_dependency_is_repaired(self):
        result, report, commands = self.exercise(missing_import=True)
        self.assertEqual(result, 0)
        self.assertTrue(any(c[-1] == 'xxhash==3.0' for c in commands))

    def test_probe_is_subprocess_offline_and_hides_cuda(self):
        completed = SimpleNamespace(stdout='REPAIR_RESULT={"ok": true, "version": "1"}\n', stderr='')
        with patch.object(repair.subprocess, 'run', return_value=completed) as execute:
            self.assertTrue(repair.probe('datasets', ROOT)['ok'])
        self.assertEqual(execute.call_args.kwargs['env']['CUDA_VISIBLE_DEVICES'], '')
        self.assertEqual(execute.call_args.kwargs['env']['HF_DATASETS_OFFLINE'], '1')
        self.assertIn('socket.socket.connect = offline', execute.call_args.args[0][3])
        with patch.object(repair.subprocess, 'run', side_effect=repair.subprocess.TimeoutExpired('probe', 1)):
            self.assertEqual(repair.probe('datasets', ROOT)['error_type'], 'Timeout')


if __name__ == '__main__':
    unittest.main()
