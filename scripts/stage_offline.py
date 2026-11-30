"""Prepare an air-gapped Linux x86_64 / CPython 3.11 installation bundle."""
from __future__ import annotations

import argparse
import email
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import urllib.request
import zipfile

from scripts.common import ROOT, dataset_paths, write_json

DATA_URL = 'https://rail.eecs.berkeley.edu/datasets/ogbench'


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def write_manifest(root):
    root = Path(root).resolve()
    entries = [{'path': str(p.relative_to(root)), 'size': p.stat().st_size, 'sha256': sha256(p)}
               for p in sorted(root.rglob('*')) if p.is_file()
               and p.name not in {'manifest.json', 'manifest.json.tmp'}]
    write_json(root / 'manifest.json', {'schema': 1, 'files': entries,
                                      'target': 'CPython 3.11 / Linux x86_64 / CUDA 12'})


def verify_manifest(root):
    root = Path(root).resolve()
    manifest = json.loads((root / 'manifest.json').read_text())
    if not manifest.get('files'):
        raise ValueError('Empty bundle manifest.')
    for entry in manifest['files']:
        path = (root / entry['path']).resolve()
        if not path.is_relative_to(root) or not path.is_file():
            raise ValueError(f'Missing or invalid bundle path: {entry["path"]}')
        if path.stat().st_size != entry['size'] or sha256(path) != entry['sha256']:
            raise ValueError(f'Checksum mismatch: {entry["path"]}')
    return manifest


def stage_data(destination, source=None):
    destination.mkdir(parents=True, exist_ok=True)
    records = []
    for target in dataset_paths(destination):
        url = f'{DATA_URL}/{target.name}'
        if not target.exists():
            partial = target.with_suffix('.npz.partial')
            if source:
                shutil.copyfile(Path(source) / target.name, partial)
            else:
                print(f'Downloading {url}', flush=True)
                with urllib.request.urlopen(url, timeout=120) as response, partial.open('wb') as out:
                    shutil.copyfileobj(response, out, length=8 * 1024 * 1024)
            if not zipfile.is_zipfile(partial):
                raise ValueError(f'Download is not an NPZ archive: {url}')
            partial.replace(target)
        records.append({'file': target.name, 'source_url': url, 'sha256': sha256(target),
                        'bytes': target.stat().st_size})
    write_json(destination / 'datasets.json', records)


def stage_source(destination):
    root = ROOT.resolve()
    destination = Path(destination).resolve()
    if root.is_relative_to(destination):
        raise ValueError('Source staging destination cannot contain or equal the source root.')
    allowed_directories = {'agents', 'utils', 'envs', 'scripts', 'configs', 'docs', 'tests'}
    allowed_names = {'train.py', 'main.py', 'evaluate_checkpoint.py', 'README.md', 'EXPERIMENT.md', 'LICENSE.md', '.gitignore', 'pytest.ini'}
    candidates = [root / name for name in allowed_names]
    candidates.extend(root.glob('requirements*.txt'))
    # Only enter approved roots. Prune even approved descendants when they are
    # the destination, hidden caches, or symlinks; never walk .venv or bundle.
    for name in sorted(allowed_directories):
        directory = root / name
        if not directory.is_dir() or directory.is_symlink() or directory.is_relative_to(destination):
            continue
        for current, directories, files in os.walk(directory, topdown=True, followlinks=False):
            current = Path(current)
            directories[:] = [name for name in directories
                              if not name.startswith('.') and name != '__pycache__'
                              and not (current / name).is_symlink()
                              and not (current / name).resolve().is_relative_to(destination)]
            candidates.extend(current / name for name in files
                              if not name.startswith('.') and Path(name).suffix in {'.py', '.sh', '.json', '.md', '.txt'})
    # Materialize all candidates BEFORE creating/copying output. Repeated
    # staging into a descendant remains finite and never copies old bundles.
    candidates = sorted({p for p in candidates if p.is_file() and not p.is_symlink()
                         and not p.resolve().is_relative_to(destination)})
    destination.mkdir(parents=True, exist_ok=True)
    for path in candidates:
        target = destination / path.relative_to(root)
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(path, target)


def stage_wheels(destination):
    destination.mkdir(parents=True, exist_ok=True)
    platforms = ['manylinux2014_x86_64'] + [f'manylinux_2_{minor}_x86_64' for minor in range(17, 29)] + ['linux_x86_64']
    platform_args = [item for platform in platforms for item in ('--platform', platform)]
    command = [sys.executable, '-m', 'pip', 'download', '--only-binary=:all:', *platform_args,
               '--python-version', '3.11', '--implementation', 'cp', '--abi', 'cp311',
               '--abi', 'abi3', '--dest', str(destination), '-r', str(ROOT / 'requirements.txt')]
    subprocess.run(command, check=True)
    versions = {}
    for wheel in destination.glob('*.whl'):
        with zipfile.ZipFile(wheel) as archive:
            metadata_path = next(n for n in archive.namelist() if n.endswith('.dist-info/METADATA'))
            metadata = email.message_from_bytes(archive.read(metadata_path))
            name, version = metadata['Name'], metadata['Version']
            if name in versions and versions[name] != version:
                raise ValueError(f'Multiple versions in wheelhouse for {name}; use a fresh bundle directory.')
            versions[name] = version
    lock = '\n'.join(f'{name}=={version}' for name, version in sorted(versions.items())) + '\n'
    (destination.parent / 'requirements-lock.txt').write_text(lock)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--bundle', type=Path, required=True)
    parser.add_argument('--source_data_dir', type=Path)
    parser.add_argument('--data_only', action='store_true', help='Download only datasets under BUNDLE/data.')
    parser.add_argument('--verify', action='store_true')
    args = parser.parse_args()
    if args.verify:
        verify_manifest(args.bundle)
        print('All manifest checksums match.')
        return
    stage_data(args.bundle / 'data', args.source_data_dir)
    if not args.data_only:
        stage_source(args.bundle / 'source')
        stage_wheels(args.bundle / 'wheels')
    write_manifest(args.bundle)
    verify_manifest(args.bundle)
    print(f'Bundle written to {args.bundle.resolve()} (target Linux x86_64, Python 3.11).')


if __name__ == '__main__':
    main()
