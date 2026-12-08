"""Repair missing evaluation package registrations; never run by an agent remotely.

Standard-library bootstrap; installation happens only when this program is run
without --check. Existing package versions are preserved. All installs disable
dependency resolution; imports run offline with CUDA hidden in child processes.
"""
from __future__ import annotations

import argparse
import ast
from datetime import datetime, timezone
import importlib.metadata as md
import json
import os
from pathlib import Path
import re
import shlex
import subprocess
import sys
import tempfile
import tomllib
from urllib.parse import unquote, urlparse

ROOT = Path(__file__).resolve().parents[2]
HARNESS_COMMIT = '88b23e2bfa16a1edbc16e9e238ed82130b3a4f56'
MODULES = dict(torch='torch', torchvision='torchvision', transformers='transformers',
    datasets='datasets', accelerate='accelerate', triton='triton',
    **{'qwen-vl-utils': 'qwen_vl_utils', 'lmms-eval': 'lmms_eval',
       'huggingface-hub': 'huggingface_hub', 'pillow': 'PIL', 'pyyaml': 'yaml',
       'opencv-python-headless': 'cv2', 'sentence-transformers': 'sentence_transformers'})
EXTRA = ('packaging', 'pandas', 'pyarrow', 'torchvision', 'av', 'einops', 'safetensors',
         'tokenizers', 'tqdm', 'pyyaml', 'setuptools', 'wheel')
LOCAL = {'lmms-eval': 'third_party/lmms-eval-v0.7.1', 'qwen-vl-utils': 'qwen-vl-utils'}


def normalize(name):
    return re.sub(r'[-_.]+', '-', name).lower()


def pins_from(path):
    pins = {}
    for line in path.read_text().splitlines():
        match = re.fullmatch(r'\s*([\w.-]+)==([^\s;#]+)\s*(?:#.*)?', line)
        if match:
            pins[normalize(match[1])] = match[2]
    pins.update({'lmms-eval': '0.7.1', 'qwen-vl-utils': '0.0.14', 'decord': '0.6.0'})
    return pins


def runner_packages(root):
    """Read the actual environment() list without importing its dependencies."""
    tree = ast.parse((root / 'evaluation/runners/run_lmms_matrix.py').read_text())
    for function in tree.body:
        if isinstance(function, ast.FunctionDef) and function.name == 'environment':
            for node in function.body:
                if isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id == 'names' for t in node.targets):
                    return [normalize(n) for n in ast.literal_eval(node.value)]
    raise ValueError('Cannot identify runner package list; refusing an incomplete sweep')


def versions():
    return {normalize(d.metadata['Name']): d.version for d in md.distributions() if d.metadata.get('Name')}


def version(name):
    try:
        return md.version(name)
    except md.PackageNotFoundError:
        return None


def stale_editable(name, expected):
    try:
        direct = json.loads(md.distribution(name).read_text('direct_url.json') or '{}')
    except (md.PackageNotFoundError, ValueError, OSError):
        return False
    url = urlparse(direct.get('url', ''))
    return (direct.get('dir_info', {}).get('editable') is True and url.scheme == 'file'
            and Path(unquote(url.path)).resolve() != expected.resolve())


PROBE = '''import importlib, json, socket, sys
def offline(*a, **kw):
    raise RuntimeError('Network access disabled during package import check')
socket.socket.connect = offline
socket.create_connection = offline
socket.getaddrinfo = offline
sys.path[:0] = json.loads(sys.argv[2])
try:
    module = importlib.import_module(sys.argv[1])
    if sys.argv[1] == 'transformers':
        from transformers import AutoProcessor, Qwen3VLForConditionalGeneration
    if sys.argv[1] == 'qwen_vl_utils':
        from qwen_vl_utils import process_vision_info
    print('REPAIR_RESULT=' + json.dumps(dict(ok=True, version=str(getattr(module, '__version__', '')),
        path=str(getattr(module, '__file__', '')))))
except Exception as error:
    print('REPAIR_RESULT=' + json.dumps(dict(ok=False, error_type=type(error).__name__,
        missing_module=getattr(error, 'name', None), error=str(error))))
'''


def probe(module, root, timeout=45):
    env = dict(os.environ, CUDA_VISIBLE_DEVICES='', HF_HUB_OFFLINE='1', HF_DATASETS_OFFLINE='1',
        TRANSFORMERS_OFFLINE='1', WANDB_MODE='disabled', PYTHONDONTWRITEBYTECODE='1',
        TOKENIZERS_PARALLELISM='false')
    # Only harness imports need forced source precedence, as in source_check().
    paths = [str(root / LOCAL['lmms-eval'])] if module == 'lmms_eval' else []
    try:
        with tempfile.TemporaryDirectory(prefix='grace-package-probe-') as cache:
            env.update(XDG_CACHE_HOME=cache, HF_HOME=cache, MPLCONFIGDIR=cache)
            result = subprocess.run([sys.executable, '-B', '-c', PROBE, module, json.dumps(paths)],
                env=env, text=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=timeout)
        lines = [s for s in result.stdout.splitlines() if s.startswith('REPAIR_RESULT=')]
        if lines:
            record = json.loads(lines[-1].split('=', 1)[1])
            record['stderr_tail'] = result.stderr[-1500:]
            return record
        return dict(ok=False, error_type='ProbeProcessError', error=result.stderr[-2000:], returncode=result.returncode)
    except subprocess.TimeoutExpired:
        return dict(ok=False, error_type='Timeout', error=f'Import exceeded {timeout} seconds')


def repair_command(name, root, pins, observed=None, gate_versions=None):
    """Never select latest; preserve an importable package's recoverable version."""
    name = normalize(name)
    command = [sys.executable, '-m', 'pip', 'install', '--disable-pip-version-check', '--no-deps']
    if name in LOCAL:
        source = root / LOCAL[name]
        if not (source / 'pyproject.toml').is_file():
            raise ValueError(f'Missing local package source: {source}; restore this checkout first')
        project = tomllib.loads((source / 'pyproject.toml').read_text()).get('project', {})
        if project.get('version') != pins.get(name):
            raise ValueError(f'{name}: local source version differs from the approved package pin')
        if name == 'lmms-eval':
            commit = subprocess.check_output(['git', '-C', str(source), 'rev-parse', 'HEAD'], text=True).strip()
            dirty = subprocess.check_output(['git', '-C', str(source), 'status', '--porcelain', '--untracked-files=all'], text=True)
            if commit != HARNESS_COMMIT or dirty:
                raise ValueError('Harness must be the clean pinned checkout before registration repair')
        return command + ['-e', str(source)], 'existing local editable source'
    observed_version = (observed or {}).get('version')
    selected = (gate_versions or {}).get(name) or observed_version or pins.get(name)
    if not selected or not re.fullmatch(r'[A-Za-z0-9.!+_-]+', selected):
        raise ValueError(f'No known version for {name}; refusing an unpinned installation')
    origin = 'gate runtime version' if (gate_versions or {}).get(name) else (
        'existing import version' if observed_version else 'repository requirements snapshot')
    if name in ('torch', 'torchvision'):
        # A generic PyPI reinstall can change the CUDA build. Require recoverable
        # build identity and use its matching official wheel index.
        build = re.search(r'\+(cu\d+|cpu)$', selected)
        if not build:
            raise ValueError(f'{name} needs its existing CUDA/CPU build identity; restore from the passed gate/environment')
        command += ['--index-url', 'https://download.pytorch.org/whl/' + build[1]]
    return command + [f'{name}=={selected}'], origin


def dependency_name(module, pins):
    top = module.split('.')[0]
    reverse = {v: k for k, v in MODULES.items()}
    name = reverse.get(top, normalize(top))
    return name if name in pins or name in LOCAL else None


def run(args, root=ROOT):
    pins = pins_from(root / 'requirements.txt')
    names = list(dict.fromkeys([*runner_packages(root), *EXTRA, *(pins if args.all_requirements else [])]))
    before = versions()
    gate_versions = {}
    if args.gate:
        gate = json.loads(args.gate.read_text())
        if gate.get('status') != 'passed':
            raise ValueError('--gate must identify a passed report')
        gate_versions = {k: gate.get('environment', {}).get(k) for k in ('torch', 'transformers', 'triton')}
    report = dict(kind='migration_package_repair', status='running', started_utc=datetime.now(timezone.utc).isoformat(),
        python=sys.executable, prefix=sys.prefix, root=str(root), check_only=args.check,
        all_requirements=args.all_requirements, before=before, packages={}, actions=[], errors=[],
        limitation='Evaluation packages and import-triggered dependencies only by default; no model/data/file or GPU correctness audit')
    attempted = set()

    def save():
        (args.output / 'report.json').write_text(json.dumps(report, indent=2) + '\n')

    def repair(name, observed=None):
        name = normalize(name)
        if name in attempted:
            return False
        attempted.add(name)
        action = None
        try:
            installed = version(name)
            moved = name in LOCAL and stale_editable(name, root / LOCAL[name])
            if installed and not moved:
                return False  # Never force-reinstall/upgrade a registered package.
            if installed and moved and installed != pins[name]:
                raise ValueError(f'{name}: moved editable version {installed} differs from local expected {pins[name]}')
            command, origin = repair_command(name, root, pins, observed, gate_versions)
            action = dict(package=name, command=command, version_source=origin,
                status='planned' if args.check else 'running')
            report['actions'].append(action)
            print(('PLAN ' if args.check else 'REPAIR ') + f'[{origin}] ' + shlex.join(command), flush=True)
            save()
            if args.check:
                return False
            with (args.output / 'install.log').open('a') as log:
                log.write('\n' + shlex.join(command) + '\n'); log.flush()
                completed = subprocess.run(command, stdout=log, stderr=subprocess.STDOUT, timeout=args.install_timeout)
            action.update(status='passed' if completed.returncode == 0 and version(name) else 'failed',
                returncode=completed.returncode, installed_version=version(name))
            if action['status'] != 'passed':
                raise ValueError(f'{name}: installation failed; inspect install.log')
            return True
        except (ValueError, OSError, subprocess.SubprocessError) as error:
            if action is not None:
                action.update(status='failed', error=str(error))
            report['errors'].append(dict(package=name, error=str(error)))
            print(f'UNRESOLVED {name}: {error}', flush=True)
            return False
        finally:
            save()

    print(f'Interpreter: {sys.executable}\nReport: {args.output / "report.json"}', flush=True)
    # Inventory all metadata first, so a broken import never hides later absences.
    for name in names:
        current = version(name)
        moved = name in LOCAL and stale_editable(name, root / LOCAL[name])
        report['packages'][name] = dict(before=current, status='registered' if current and not moved else 'missing_or_moved')
        if not current or moved:
            print(f'MISSING/MOVED {name}', flush=True)
    save()
    for name in names:
        if report['packages'][name]['status'] == 'missing_or_moved':
            observed = probe(MODULES.get(name, name.replace('-', '_')), root, args.import_timeout)
            repair(name, observed if observed.get('ok') else None)
    # Resolve import-triggered missing transitive modules, each at most once.
    # This does not attempt arbitrary replacements for binary/ABI/import errors.
    for name in list(dict.fromkeys([*runner_packages(root), *EXTRA])):
        module = MODULES.get(name, name.replace('-', '_'))
        # Build tooling metadata is checked above; importing setuptools after
        # unrelated packages can spuriously trigger distutils order issues.
        if name in ('setuptools', 'wheel'):
            continue
        for attempt in range(20):
            print(f'IMPORT {module}', flush=True)
            result = probe(module, root, args.import_timeout)
            if result.get('ok'):
                break
            missing = result.get('missing_module')
            target = dependency_name(missing, pins) if missing and result.get('error_type') == 'ModuleNotFoundError' else None
            if not target or not repair(target):
                break
        report['packages'][name]['import'] = result
        save()
    after = versions()
    report['after'] = after
    report['changed_existing_versions'] = {name: dict(before=v, after=after.get(name))
        for name, v in before.items() if after.get(name) != v}
    missing = [name for name in names if version(name) is None]
    broken = [name for name, record in report['packages'].items() if record.get('import', {}).get('ok') is False]
    moved = [name for name in names if name in LOCAL and stale_editable(name, root / LOCAL[name])]
    mismatches = {name: dict(expected=expected, actual=version(name)) for name, expected in gate_versions.items()
                  if expected and version(name) != expected}
    for name, record in report['packages'].items():
        record.update(after=version(name), status='failed' if name in missing or name in broken or name in moved else 'passed')
    report.update(missing_metadata=missing, failed_imports=broken, stale_editable_registrations=moved,
        gate_version_mismatches=mismatches,
        status='failed' if missing or broken or moved or mismatches or report['errors'] or report['changed_existing_versions'] else 'passed',
        finished_utc=datetime.now(timezone.utc).isoformat())
    save()
    print(f"{report['status'].upper()}: missing metadata={len(missing)}, failed imports={len(broken)}, "
          f"repair errors={len(report['errors'])}; {args.output / 'report.json'}", flush=True)
    return 0 if report['status'] == 'passed' else 1


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--check', action='store_true', help='Inventory and print proposed repairs without installing')
    parser.add_argument('--all-requirements', action='store_true', help='Also restore missing metadata for every requirements.txt entry; never upgrade existing entries')
    parser.add_argument('--gate', type=Path, help='Passed W8 report supplying exact numerical-runtime versions')
    parser.add_argument('--output', type=Path, help='New report directory; existing directories are refused')
    parser.add_argument('--import-timeout', type=int, default=45)
    parser.add_argument('--install-timeout', type=int, default=600)
    args = parser.parse_args()
    if min(args.import_timeout, args.install_timeout) <= 0:
        parser.error('Timeouts must be positive')
    args.output = args.output or ROOT / 'outputs/migration_package_repair' / datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S_%fZ')
    args.output.mkdir(parents=True, exist_ok=False)
    raise SystemExit(run(args))


if __name__ == '__main__':
    main()
