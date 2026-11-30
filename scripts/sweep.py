"""Run 24 sequential jobs, each synchronously using all eight visible GPUs."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import shlex
import subprocess
import time

from scripts.common import (ROOT, build_command, digest, job_grid, load_profile, require_datasets,
                            require_eight_device_audit, runtime_environment, write_json, validate_calibration)
from scripts.gpu_monitor import GPUMonitor, preflight


def is_complete(directory, steps):
    path = Path(directory) / 'status.json'
    if not path.exists():
        return False
    status = json.loads(path.read_text())
    return status.get('status') == 'complete' and status.get('step', 0) >= steps and status.get('evaluations_complete') is True


def supervised_run_complete(job, *, allow_cpu=False):
    if not is_complete(job['output_dir'], job['steps']):
        return False
    receipt_path = Path(job['output_dir']) / 'supervisor_success.json'
    if not receipt_path.is_file():
        raise ValueError(f'Runtime completed without supervisor verification: {job["output_dir"]}. '
                         'Inspect the failed monitor/audit; use a new output directory for a verified rerun.')
    receipt = json.loads(receipt_path.read_text())
    if (receipt.get('run_verified') is not True or receipt.get('job_sha256') != digest(job)
            or receipt.get('hardware_verified') is not (not allow_cpu)):
        raise ValueError(f'Invalid supervisor verification receipt: {receipt_path}')
    return True


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset_dir', required=True)
    parser.add_argument('--output_dir', type=Path, default=Path('outputs/throughput'))
    parser.add_argument('--profile', default='calibration/selected.json',
                        help='Validated selected.json, or quality for the unsaturated paper-sized control.')
    parser.add_argument('--dry_run', action='store_true')
    parser.add_argument('--allow_cpu', action='store_true', help='Correctness checks only; no H100 throughput claim.')
    args = parser.parse_args()
    profile = load_profile(args.profile)
    if args.allow_cpu:
        profile['allow_cpu'] = True
    jobs = list(job_grid(profile, args.dataset_dir, args.output_dir))
    if args.dry_run:
        for job in jobs:
            print(shlex.join(build_command(job)))
        return
    hardware = preflight(args.allow_cpu)
    if args.profile != 'quality' and not args.allow_cpu:
        selection = json.loads(Path(args.profile).read_text())
        validate_calibration(selection, profile, hardware)
    require_datasets(args.dataset_dir)
    write_json(args.output_dir / 'preflight.json', hardware)
    plan = {'jobs': jobs, 'sha256': digest(jobs)}
    plan_path = args.output_dir / 'queue_plan.json'
    if plan_path.exists() and json.loads(plan_path.read_text()).get('sha256') != plan['sha256']:
        parser.error('Output directory belongs to a different experiment; choose a new output directory.')
    write_json(plan_path, plan)
    for position, job in enumerate(jobs):
        run_dir = Path(job['output_dir'])
        if supervised_run_complete(job, allow_cpu=args.allow_cpu):
            print(f'Skipping completed run {run_dir}', flush=True)
            continue
        run_dir.mkdir(parents=True, exist_ok=True)
        command_config = dict(job)
        if (run_dir / 'checkpoint.pkl').exists():
            command_config['resume'] = True
        command = build_command(command_config)
        write_json(args.output_dir / 'queue_status.json', {'status': 'running', 'job_index': position,
                   'total_jobs': len(jobs), 'run': str(run_dir), 'started_at': time.time()})
        print(f'[{position + 1}/{len(jobs)}] {shlex.join(command)}', flush=True)
        # Each restart retains its own trace rather than replacing prior evidence.
        trace = args.output_dir / '_monitor' / job['env_name'] / job['method'] / f'seed_{job["seed"]}_{time.time_ns()}.csv'
        with GPUMonitor(trace, enabled=not args.allow_cpu) as monitor:
            with (run_dir / 'console.log').open('a') as log:
                result = subprocess.run(command, cwd=ROOT, env=runtime_environment(),
                                        stdout=log, stderr=subprocess.STDOUT)
        if result.returncode or monitor.errors or not is_complete(run_dir, job['steps']):
            write_json(args.output_dir / 'queue_status.json', {'status': 'failed', 'job_index': position,
                       'run': str(run_dir), 'returncode': result.returncode, 'monitor_errors': monitor.errors})
            raise SystemExit(f'Run failed or evaluation incomplete: {run_dir}. Fix and rerun the same command to resume.')
        require_eight_device_audit(json.loads((run_dir / 'device_audit.json').read_text()))
        write_json(run_dir / 'supervisor_success.json', {'run_verified': True,
                   'job_sha256': digest(job), 'hardware_verified': not args.allow_cpu,
                   'gpu_trace': str(trace), 'verified_at': time.time()})
    write_json(args.output_dir / 'queue_status.json', {'status': 'complete', 'total_jobs': len(jobs),
                                                    'finished_at': time.time()})
    print('All 24 training runs and their queued CPU evaluations completed.')


if __name__ == '__main__':
    main()
