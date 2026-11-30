"""Choose one common batch for all methods and tasks, using measured eight-GPU evidence."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import shlex
import subprocess

from scripts.common import (ROOT, METHODS, ENVS, build_command, digest, load_profile,
                            require_datasets, require_eight_device_audit, runtime_environment, write_json,
                            source_fingerprint, software_versions)
from scripts.gpu_monitor import GPUMonitor, preflight, summarize_gpu_csv


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset_dir', required=True)
    parser.add_argument('--output_dir', type=Path, default=Path('calibration'))
    parser.add_argument('--profile', default='throughput')
    parser.add_argument('--batches', default='8192,16384,32768')
    parser.add_argument('--benchmark_steps', type=int, default=1000)
    parser.add_argument('--warmup_steps', type=int, default=50)
    parser.add_argument('--min_utilization', type=float, default=90)
    parser.add_argument('--min_samples', type=int, default=10)
    parser.add_argument('--allow_cpu', action='store_true')
    parser.add_argument('--dry_run', action='store_true')
    args = parser.parse_args()
    if not 0 <= args.min_utilization <= 100 or args.min_samples < 1:
        parser.error('Invalid utilization threshold or sample count.')
    profile = load_profile(args.profile)
    batches = [int(v) for v in args.batches.split(',')]
    if any(b <= 0 or b % profile['mesh_data'] for b in batches):
        parser.error('Each positive global batch must divide the data mesh.')
    if not args.dry_run:
        require_datasets(args.dataset_dir)
        hardware = preflight(args.allow_cpu)
        write_json(args.output_dir / 'preflight.json', hardware)
        if (args.output_dir / 'selected.json').exists():
            parser.error('selected.json already exists; use a fresh calibration directory.')
    reports = []
    for batch_size in batches:
        candidate = dict(profile, batch_size=batch_size)
        results = []
        for env_name in ENVS:
            for method in METHODS:
                run_dir = args.output_dir / f'batch_{batch_size}' / env_name / method
                config = dict(candidate, method=method, env_name=env_name, seed=0,
                              dataset_dir=str(Path(args.dataset_dir).resolve()),
                              output_dir=str(run_dir.resolve()), eval_interval=0,
                              benchmark_steps=args.benchmark_steps, warmup_steps=args.warmup_steps)
                if args.allow_cpu:
                    config['allow_cpu'] = True
                command = build_command(config)
                print(shlex.join(command), flush=True)
                if args.dry_run:
                    continue
                run_dir.mkdir(parents=True, exist_ok=True)
                record = {'method': method, 'env_name': env_name, 'config': config}
                with GPUMonitor(run_dir / 'gpu.csv', enabled=not args.allow_cpu) as monitor:
                    with (run_dir / 'console.log').open('w') as log:
                        completed = subprocess.run(command, cwd=ROOT, env=runtime_environment(),
                                                   stdout=log, stderr=subprocess.STDOUT)
                try:
                    if completed.returncode:
                        raise ValueError(f'Runtime exited {completed.returncode}; inspect console.log')
                    benchmark = json.loads((run_dir / 'benchmark.json').read_text())
                    audit = json.loads((run_dir / 'device_audit.json').read_text())
                    require_eight_device_audit(audit)
                    record['benchmark'] = benchmark
                    if args.allow_cpu:
                        raise ValueError('CPU smoke tests cannot select a validated H100 configuration.')
                    if monitor.errors:
                        raise ValueError(f'GPU monitor failed: {monitor.errors}')
                    gpu = summarize_gpu_csv(run_dir / 'gpu.csv', benchmark['measurement_start_time'],
                                            benchmark['measurement_end_time'])
                    record['gpu'] = gpu
                    passed = (len(gpu['per_gpu']) == 8 and gpu['min_samples_per_gpu'] >= args.min_samples
                              and gpu['min_mean_utilization'] >= args.min_utilization)
                    record['passed'] = passed
                    if not passed:
                        record['reason'] = 'Insufficient all-device utilization or measurement duration.'
                except (ValueError, OSError, KeyError) as exc:
                    record.update(passed=False, reason=str(exc))
                results.append(record)
                write_json(run_dir / 'calibration_result.json', record)
        if args.dry_run:
            continue
        report = {'profile': candidate, 'results': results}
        reports.append(report)
        write_json(args.output_dir / 'report.json', reports)
        if len(results) == len(ENVS) * len(METHODS) and all(r['passed'] for r in results):
            write_json(args.output_dir / 'selected.json', {
                'profile': candidate, 'profile_sha256': digest(candidate), 'hardware_validated': True,
                'min_utilization': args.min_utilization, 'min_samples': args.min_samples,
                'gpu_uuids': [g['uuid'] for g in hardware['gpus']],
                'source_sha256': source_fingerprint(), 'software_versions': software_versions(),
                'results': results,
                'selection_rule': 'First ascending candidate passing all 4 methods x 2 environments.'})
            print('Selected common configuration: ' + str(args.output_dir / 'selected.json'))
            return
    if not args.dry_run:
        raise SystemExit('No common configuration passed. Calibration stopped; no training sweep launched. '
                         'Inspect report.json, increase benchmark duration or revise the common profile. '
                         'Utilization is not a guarantee of peak FLOPs efficiency.')


if __name__ == '__main__':
    main()
