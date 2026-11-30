"""Export step and measured accelerator-time learning curves without inventing missing results."""
from __future__ import annotations

import argparse
from collections import defaultdict
import csv
import json
from pathlib import Path
import statistics

from scripts.common import ENVS, METHODS, digest, write_json


def read_json_lines(path):
    records = []
    for number, line in enumerate(path.read_text().splitlines(), 1):
        if line.strip():
            try:
                records.append(json.loads(line))
            except json.JSONDecodeError as exc:
                raise ValueError(f'Malformed {path}:{number}; do not silently discard incomplete records.') from exc
    return records


def write_csv(path, rows, fields):
    with path.open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def summarize(root, destination):
    root, destination = Path(root), Path(destination)
    destination.mkdir(parents=True, exist_ok=True)
    rows, issues, skipped_runs, seen_runs = [], [], [], set()
    optimizer_configs = {}
    for run_dir in sorted(p for p in root.glob('*/*/seed_*') if p.is_dir()):
        relative = str(run_dir.relative_to(root))
        seen_runs.add(relative)
        path = run_dir / 'metrics.jsonl'
        try:
            status = json.loads((run_dir / 'status.json').read_text())
            if status.get('status') != 'complete' or status.get('evaluations_complete') is not True:
                raise ValueError('Training and evaluation have not both completed.')
            if not path.is_file():
                raise ValueError('Completed status has no metrics file.')
            agent_config = json.loads((run_dir / 'config.json').read_text())['agent']
            # The original release predates this key and used Adam.
            optimizer = agent_config.get('optimizer', 'adam')
            fields = ('lr',) if optimizer == 'adam' else (
                'muon_lr', 'aux_lr', 'muon_momentum', 'muon_ns_steps', 'muon_ns_dtype', 'weight_decay')
            optimizer_config = {'optimizer': optimizer, **{key: agent_config.get(key) for key in fields}}
            optimizer_hash = digest(optimizer_config)
            optimizer_configs[optimizer_hash] = optimizer_config
        except (OSError, ValueError, KeyError) as exc:
            reason = f'{relative}: skipped: {exc}'
            issues.append(reason)
            skipped_runs.append({'run': relative, 'reason': str(exc)})
            continue
        env_name, method, seed_name = path.relative_to(root).parts[:3]
        records = read_json_lines(path)
        # On resume a repeated step supersedes its prior record.
        training = {r['step']: r for r in records if r.get('type') == 'training'}
        evaluation = {r['step']: r for r in records if r.get('type') == 'evaluation'}
        if not evaluation:
            reason = 'Completed status has no evaluation records.'
            issues.append(f'{relative}: {reason}')
            skipped_runs.append({'run': relative, 'reason': reason})
            continue
        for step, result in sorted(evaluation.items()):
            if step not in training:
                issues.append(f'{path}: evaluation at step {step} has no exact training-time sample.')
            seconds = training.get(step, {}).get('training_seconds')
            rows.append({'env_name': env_name, 'method': method, 'seed': int(seed_name.split('_')[1]),
                         'optimizer': optimizer, 'optimizer_config_sha256': optimizer_hash,
                         'step': step, 'success': result['success'], 'training_seconds': seconds,
                         'gpu_hours': 8 * seconds / 3600 if seconds is not None else None,
                         'evaluation_seconds': result.get('evaluation_seconds')})
    grouped = defaultdict(list)
    for row in rows:
        grouped[(row['env_name'], row['method'], row['optimizer'], row['optimizer_config_sha256'], row['step'])].append(row)
    summary = []
    for (env_name, method, optimizer, optimizer_hash, step), members in sorted(grouped.items()):
        successes = [r['success'] for r in members]
        times = [r['training_seconds'] for r in members if r['training_seconds'] is not None]
        summary.append({'env_name': env_name, 'method': method, 'step': step,
                        'optimizer': optimizer, 'optimizer_config_sha256': optimizer_hash,
                        'seeds_observed': len(members), 'seeds_expected': 3,
                        'success_mean': statistics.mean(successes),
                        'success_sample_std': statistics.stdev(successes) if len(successes) > 1 else None,
                        'training_seconds_mean': statistics.mean(times) if len(times) == len(members) else None})
    write_csv(destination / 'learning_curves.csv', rows,
              ['env_name', 'method', 'optimizer', 'optimizer_config_sha256', 'seed', 'step', 'success',
               'training_seconds', 'gpu_hours', 'evaluation_seconds'])
    write_csv(destination / 'summary.csv', summary,
              ['env_name', 'method', 'optimizer', 'optimizer_config_sha256', 'step', 'seeds_observed', 'seeds_expected', 'success_mean',
               'success_sample_std', 'training_seconds_mean'])
    expected_runs = {f'{env}/{method}/seed_{seed}' for env in ENVS for method in METHODS for seed in range(3)}
    write_json(destination / 'report.json', {'evaluations': len(rows), 'issues': issues,
               'optimizer_configs': optimizer_configs,
               'skipped_runs': skipped_runs, 'missing_runs': sorted(expected_runs - seen_runs),
               'note': 'GPU-hours = eight devices x measured learner seconds. This is a time budget, not measured FLOPs. '
                       'Compilation and final evaluation drain are excluded; sampling and in-loop overhead are included. '
                       'Missing seeds are reported, never replaced with zeros.'})
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input_dir', default='outputs/throughput')
    parser.add_argument('--output_dir', default='results/throughput')
    args = parser.parse_args()
    rows = summarize(args.input_dir, args.output_dir)
    print(f'Exported {len(rows)} observed evaluations to {args.output_dir}.')


if __name__ == '__main__':
    main()
