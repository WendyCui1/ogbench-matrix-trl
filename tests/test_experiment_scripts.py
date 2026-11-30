import csv
import json
import tempfile
import unittest
import shutil
from unittest.mock import patch
from pathlib import Path

from scripts.common import (METHODS, ENVS, build_command, digest, load_profile, job_grid,
                            require_eight_device_audit, validate_calibration)
from scripts.gpu_monitor import summarize_gpu_csv
from scripts.stage_offline import stage_source, write_manifest, verify_manifest
from scripts.sweep import is_complete, supervised_run_complete
from scripts.summarize import summarize


class ExperimentScriptTests(unittest.TestCase):
    def test_24_jobs_use_same_eight_device_config(self):
        profile = load_profile('throughput')
        jobs = list(job_grid(profile, '/data', '/runs'))
        self.assertEqual(len(jobs), 24)
        self.assertEqual(len({(j['method'], j['env_name'], j['seed']) for j in jobs}), 24)
        for job in jobs:
            self.assertEqual(job['mesh_data'] * job['mesh_model'], 8)
            self.assertEqual(job['batch_size'], profile['batch_size'])
            self.assertEqual(job['steps'], 1_000_000)
            cmd = build_command(job)
            self.assertNotIn('mpirun', cmd)
            self.assertEqual(cmd.count('--method'), 1)

    def test_unknown_profile_key_cannot_silently_change_experiment(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'bad.json'
            profile = load_profile('throughput')
            profile['batch_szie'] = 4096
            path.write_text(json.dumps(profile))
            with self.assertRaises(ValueError):
                load_profile(path)

    def test_commands_parse_with_actual_runtime_cli(self):
        from train import parser, validate_arguments
        for profile_name in ('quality', 'throughput'):
            for job in job_grid(load_profile(profile_name), '/data', '/runs'):
                args = parser().parse_args(build_command(job)[2:])
                validate_arguments(args)
                self.assertEqual(args.actor_bc_weight, 1.0)

    def test_calibration_cannot_transfer_to_other_gpus_or_software(self):
        profile = load_profile('throughput')
        hardware = {'gpus': [{'uuid': str(i)} for i in range(8)]}
        record = {'profile_sha256': digest(profile), 'hardware_validated': True,
                  'gpu_uuids': [str(i) for i in range(8)], 'source_sha256': 'abc',
                  'software_versions': {'jax': '0.4.35'}}
        with patch('scripts.common.source_fingerprint', return_value='abc'), patch(
                'scripts.common.software_versions', return_value={'jax': '0.4.35'}):
            validate_calibration(record, profile, hardware)
            with self.assertRaises(ValueError):
                validate_calibration(dict(record, gpu_uuids=['other'] * 8), profile, hardware)
            with self.assertRaises(ValueError):
                validate_calibration(dict(record, source_sha256='changed'), profile, hardware)
            with self.assertRaises(ValueError):
                validate_calibration(dict(record, software_versions={}), profile, hardware)

    def test_completion_requires_evaluation_drain(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'status.json'
            path.write_text(json.dumps({'status': 'complete', 'step': 1000000, 'evaluations_complete': False}))
            self.assertFalse(is_complete(directory, 1000000))
            path.write_text(json.dumps({'status': 'complete', 'step': 1000000, 'evaluations_complete': True}))
            self.assertTrue(is_complete(directory, 1000000))

    def test_sweep_cannot_skip_runtime_complete_without_supervisor_evidence(self):
        with tempfile.TemporaryDirectory() as directory:
            job = dict(load_profile('throughput'), output_dir=directory)
            root = Path(directory)
            (root / 'status.json').write_text(json.dumps({
                'status': 'complete', 'step': 1000000, 'evaluations_complete': True}))
            with self.assertRaisesRegex(ValueError, 'supervisor'):
                supervised_run_complete(job, allow_cpu=False)
            receipt = {'run_verified': True, 'job_sha256': digest(job), 'hardware_verified': True}
            (root / 'supervisor_success.json').write_text(json.dumps(receipt))
            self.assertTrue(supervised_run_complete(job, allow_cpu=False))
            with self.assertRaises(ValueError):
                supervised_run_complete(dict(job, batch_size=16384), allow_cpu=False)
            (root / 'supervisor_success.json').write_text(json.dumps(dict(receipt, hardware_verified=False)))
            with self.assertRaises(ValueError):
                supervised_run_complete(job, allow_cpu=False)
            self.assertTrue(supervised_run_complete(job, allow_cpu=True))

    def test_summary_does_not_fill_missing_seeds_with_zero(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            run = root / 'runs' / ENVS[0] / 'dual' / 'seed_0'
            run.mkdir(parents=True)
            records = [{'type': 'training', 'step': 100, 'training_seconds': 20},
                       {'type': 'evaluation', 'step': 100, 'success': .75, 'evaluation_seconds': 3}]
            (run / 'metrics.jsonl').write_text('\n'.join(json.dumps(r) for r in records))
            (run / 'status.json').write_text(json.dumps({'status': 'complete', 'evaluations_complete': True}))
            (run / 'config.json').write_text(json.dumps({'agent': {'lr': 3e-4}}))
            rows = summarize(root / 'runs', root / 'summary')
            self.assertEqual(rows[0]['success'], .75)
            with (root / 'summary' / 'summary.csv').open() as stream:
                row = next(csv.DictReader(stream))
            self.assertEqual(row['seeds_observed'], '1')
            self.assertEqual(row['seeds_expected'], '3')
            self.assertEqual(row['success_sample_std'], '')

    def test_source_bundle_inside_repo_never_recurses_or_copies_unapproved_trees(self):
        for destination_name in ('bundle/source', 'docs/export'):
            with self.subTest(destination=destination_name), tempfile.TemporaryDirectory() as directory:
                root = Path(directory)
                for name in ('README.md', 'agents/model.py', 'docs/design.md', 'outputs/README.md', '.venv/pkg/train.py'):
                    path = root / name
                    path.parent.mkdir(parents=True, exist_ok=True)
                    path.write_text(name)
                original_copy = shutil.copyfile
                copied = []

                def bounded_copy(source, target, *args, **kwargs):
                    copied.append(Path(source).resolve().relative_to(root.resolve()))
                    if len(copied) > 10:
                        self.fail('Source staging recursively copies its own destination.')
                    return original_copy(source, target, *args, **kwargs)

                with patch('scripts.stage_offline.ROOT', root), patch(
                        'scripts.stage_offline.shutil.copyfile', side_effect=bounded_copy):
                    stage_source(root / destination_name)
                    stage_source(root / destination_name)  # Existing bundle must also be excluded.
                self.assertEqual(set(copied), {Path('README.md'), Path('agents/model.py'), Path('docs/design.md')})
                files = {p.relative_to(root / destination_name) for p in (root / destination_name).rglob('*') if p.is_file()}
                self.assertEqual(files, set(copied))

    def test_summary_excludes_failed_unfinished_and_unconfirmed_runs(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            statuses = [
                {'status': 'complete', 'evaluations_complete': True},
                {'status': 'running', 'evaluations_complete': False},
                {'status': 'failed', 'evaluations_complete': True},
                {'status': 'complete', 'evaluations_complete': False},
                None,
            ]
            for seed, status in enumerate(statuses):
                run = root / 'runs' / ENVS[0] / 'dual' / f'seed_{seed}'
                run.mkdir(parents=True)
                records = [{'type': 'training', 'step': 100, 'training_seconds': 20},
                           {'type': 'evaluation', 'step': 100, 'success': .75 if seed == 0 else .01}]
                (run / 'metrics.jsonl').write_text('\n'.join(json.dumps(r) for r in records))
                (run / 'config.json').write_text(json.dumps({'agent': {'lr': 3e-4}}))
                if status:
                    (run / 'status.json').write_text(json.dumps(status))
            rows = summarize(root / 'runs', root / 'summary')
            self.assertEqual(len(rows), 1)
            self.assertEqual(rows[0]['success'], .75)
            report = json.loads((root / 'summary' / 'report.json').read_text())
            self.assertEqual(len(report['skipped_runs']), 4)
            self.assertTrue(report['missing_runs'])

    def test_summary_never_merges_different_optimizer_settings(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for seed, config in enumerate(({'lr': 3e-4},
                    {'optimizer': 'muon', 'muon_lr': .02, 'aux_lr': 3e-4},
                    {'optimizer': 'muon', 'muon_lr': .01, 'aux_lr': 3e-4})):
                run = root / 'runs' / ENVS[0] / 'dual' / f'seed_{seed}'
                run.mkdir(parents=True)
                (run / 'status.json').write_text(json.dumps({'status': 'complete', 'evaluations_complete': True}))
                (run / 'config.json').write_text(json.dumps({'agent': config}))
                records = [{'type': 'training', 'step': 100, 'training_seconds': 20},
                           {'type': 'evaluation', 'step': 100, 'success': seed / 2}]
                (run / 'metrics.jsonl').write_text('\n'.join(json.dumps(r) for r in records))
            summarize(root / 'runs', root / 'summary')
            with (root / 'summary' / 'summary.csv').open() as stream:
                rows = list(csv.DictReader(stream))
            self.assertEqual(len(rows), 3)
            self.assertEqual({r['optimizer'] for r in rows}, {'adam', 'muon'})
            self.assertEqual({r['seeds_observed'] for r in rows}, {'1'})
            self.assertEqual(len({r['optimizer_config_sha256'] for r in rows}), 3)

    def test_audit_rejects_declared_devices_without_array_placement(self):
        with self.assertRaises(ValueError):
            require_eight_device_audit({'device_count': 8})
        with self.assertRaises(ValueError):
            require_eight_device_audit({'device_count': 4, 'all_devices_used': True})
        require_eight_device_audit({'device_count': 8, 'all_devices_used': True})

    def test_utilization_checks_each_card_and_only_measured_window(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'gpu.csv'
            with path.open('w', newline='') as f:
                w = csv.DictWriter(f, fieldnames=['timestamp', 'uuid', 'utilization_gpu', 'memory_used_mib'])
                w.writeheader()
                for timestamp in [1, 10, 11]:
                    for gpu in range(8):
                        w.writerow(dict(timestamp=timestamp, uuid=str(gpu), utilization_gpu=0 if timestamp == 1 else (10 if gpu == 7 else 99), memory_used_mib=2000))
            result = summarize_gpu_csv(path, 10, 11)
            self.assertEqual(len(result['per_gpu']), 8)
            self.assertEqual(result['min_mean_utilization'], 10)
            self.assertEqual(result['per_gpu']['0']['mean_utilization'], 99)

    def test_manifest_detects_tampering_and_missing_files(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / 'data').mkdir()
            payload = root / 'data' / 'a.npz'
            payload.write_bytes(b'original')
            write_manifest(root)
            verify_manifest(root)
            payload.write_bytes(b'corrupt')
            with self.assertRaises(ValueError):
                verify_manifest(root)
            payload.unlink()
            with self.assertRaises(ValueError):
                verify_manifest(root)


if __name__ == '__main__':
    unittest.main()
