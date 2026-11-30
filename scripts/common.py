"""Shared experiment specification. This module has no JAX dependency."""
from __future__ import annotations

import hashlib
import itertools
import json
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
METHODS = ('trl', 'crl', 'dual', 'transitive')
ENVS = ('antmaze-large-navigate-v0', 'cube-double-play-v0')
CLI_KEYS = {
    'method', 'env_name', 'dataset_dir', 'output_dir', 'seed', 'steps', 'batch_size',
    'width', 'depth', 'latent_dim', 'num_bridges', 'bridge_block_size', 'actor_bc_weight',
    'matrix_goal_count', 'goal_block_size', 'consistency_weight', 'mesh_data',
    'mesh_model', 'eval_interval', 'eval_episodes', 'checkpoint_interval',
    'log_interval', 'resume', 'benchmark_steps', 'warmup_steps', 'allow_cpu',
    'optimizer', 'adam_lr', 'muon_lr', 'aux_lr', 'muon_momentum', 'muon_ns_steps',
    'muon_ns_dtype', 'weight_decay',
}
BOOL_KEYS = {'resume', 'allow_cpu'}


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True) + '\n')
    temporary.replace(path)


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def load_profile(name):
    path = Path(name)
    if not path.is_file():
        path = ROOT / 'configs' / f'{name}.json'
    profile = json.loads(path.read_text())
    # A calibration record embeds the selected common runtime profile.
    if 'profile' in profile:
        profile = profile['profile']
    unknown = set(profile) - CLI_KEYS
    if unknown:
        raise ValueError(f'Unknown profile fields: {sorted(unknown)}')
    if profile['mesh_data'] * profile['mesh_model'] != 8:
        raise ValueError('Every experiment must use an eight-device mesh.')
    if profile['batch_size'] % profile['mesh_data']:
        raise ValueError('Global batch must divide the data mesh.')
    return profile


def job_grid(profile, dataset_dir, output_root, seeds=(0, 1, 2)):
    for env_name, method, seed in itertools.product(ENVS, METHODS, seeds):
        yield dict(profile, method=method, env_name=env_name, seed=seed,
                   dataset_dir=str(Path(dataset_dir).resolve()),
                   output_dir=str(Path(output_root).resolve() / env_name / method / f'seed_{seed}'))


def build_command(config, python=sys.executable):
    unknown = set(config) - CLI_KEYS
    if unknown:
        raise ValueError(f'Unknown runtime fields: {sorted(unknown)}')
    command = [str(python), str(ROOT / 'train.py')]
    for key, value in sorted(config.items()):
        if key in BOOL_KEYS:
            if value:
                command.append('--' + key)
        else:
            command.extend(['--' + key, str(value)])
    return command


def require_eight_device_audit(audit):
    if audit.get('device_count') != 8 or audit.get('all_devices_used') is not True:
        raise ValueError('Runtime audit does not confirm eight devices with actual array placement.')


def dataset_paths(directory):
    directory = Path(directory)
    return [directory / f'{env}{suffix}.npz' for env in ENVS for suffix in ('', '-val')]


def require_datasets(directory):
    missing = [str(p) for p in dataset_paths(directory) if not p.is_file()]
    if missing:
        raise FileNotFoundError('Stage all training and validation files: ' + ', '.join(missing))


def runtime_environment():
    env = os.environ.copy()
    env.setdefault('WANDB_MODE', 'disabled')
    env.setdefault('XLA_PYTHON_CLIENT_PREALLOCATE', 'false')
    env.setdefault('OMP_NUM_THREADS', '4')
    return env


def source_fingerprint():
    """Bind calibration to executable source and requirement pins, not just profile labels."""
    paths = list(ROOT.glob('*.py')) + list(ROOT.glob('requirements*.txt'))
    for directory in ('agents', 'utils', 'envs', 'scripts'):
        paths.extend((ROOT / directory).glob('*.py'))
    return digest({str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest()
                   for p in sorted(paths)})


def software_versions():
    from importlib.metadata import distributions, version
    versions = {name: version(name) for name in ('jax', 'jaxlib', 'flax', 'optax', 'numpy', 'ogbench')}
    for package in distributions():
        name = (package.metadata['Name'] or '').lower().replace('_', '-')
        if name.startswith(('nvidia-', 'jax-cuda')):
            versions[name] = package.version
    return versions


def validate_calibration(selection, profile, hardware):
    if selection.get('hardware_validated') is not True or selection.get('profile_sha256') != digest(profile):
        raise ValueError('Use an unmodified selected.json from successful calibration.')
    calibrated = set(selection.get('gpu_uuids', []))
    present = {r['uuid'] for r in hardware.get('gpus', [])}
    if len(calibrated) != 8 or calibrated != present:
        raise ValueError('GPU UUIDs differ from calibration; calibrate on this server before sweeping.')
    if selection.get('source_sha256') != source_fingerprint() or selection.get('software_versions') != software_versions():
        raise ValueError('Source or software versions changed since calibration; recalibrate.')
