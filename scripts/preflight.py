"""Validate datasets, GPU hardware, and JAX CUDA device visibility."""
import argparse
import json
import platform
import subprocess
import sys

from scripts.common import require_datasets, runtime_environment, write_json
from scripts.gpu_monitor import preflight


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset_dir', required=True)
    parser.add_argument('--output', default='preflight.json')
    parser.add_argument('--allow_cpu', action='store_true')
    args = parser.parse_args()
    require_datasets(args.dataset_dir)
    result = preflight(args.allow_cpu)
    result.update(python=sys.version, machine=platform.machine(), platform=platform.platform())
    if not args.allow_cpu and (sys.version_info[:2] != (3, 11) or platform.system() != 'Linux'):
        raise RuntimeError('The supported H100 environment is Linux with Python 3.11.')
    code = 'import json,jax; print(json.dumps([{"id":d.id,"platform":d.platform,"kind":d.device_kind} for d in jax.devices()]))'
    result['jax_devices'] = json.loads(subprocess.check_output([sys.executable, '-c', code],
                                      text=True, env=runtime_environment()).strip())
    if not args.allow_cpu and (len(result['jax_devices']) != 8 or any(d['platform'] != 'gpu' for d in result['jax_devices'])):
        raise RuntimeError('JAX must see exactly eight CUDA devices, not a CPU fallback.')
    write_json(args.output, result)
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
