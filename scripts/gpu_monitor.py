"""Sample all CUDA-visible GPUs once per second without importing JAX."""
from __future__ import annotations

import csv
import io
import os
from pathlib import Path
import statistics
import subprocess
import threading
import time

FIELDS = ['index', 'uuid', 'name', 'utilization.gpu', 'memory.used', 'memory.total', 'power.draw', 'temperature.gpu']
CSV_FIELDS = ['timestamp', 'index', 'uuid', 'name', 'utilization_gpu', 'memory_used_mib', 'memory_total_mib', 'power_w', 'temperature_c']


def query_gpus():
    output = subprocess.check_output(['nvidia-smi', '--query-gpu=' + ','.join(FIELDS),
                                      '--format=csv,noheader,nounits'], text=True, timeout=10)
    rows = [dict(zip(FIELDS, [cell.strip() for cell in row])) for row in csv.reader(io.StringIO(output)) if row]
    visible = os.environ.get('CUDA_VISIBLE_DEVICES')
    if visible is not None:
        tokens = [part.strip() for part in visible.split(',') if part.strip()]
        rows = [row for row in rows if row['index'] in tokens or any(row['uuid'].startswith(t) for t in tokens)]
    return rows


def preflight(allow_cpu=False):
    if allow_cpu:
        return {'hardware_validated': False, 'reason': 'CPU-only correctness smoke test'}
    rows = query_gpus()
    if len(rows) != 8:
        raise RuntimeError(f'Need exactly eight visible GPUs, found {len(rows)}. Set CUDA_VISIBLE_DEVICES.')
    for row in rows:
        if 'H100' not in row['name'] or float(row['memory.total']) < 75000:
            raise RuntimeError(f'Expected H100 with at least 75000 MiB: {row}')
    return {'hardware_validated': True, 'gpus': rows}


class GPUMonitor:
    def __init__(self, path, enabled=True):
        self.path = Path(path)
        self.enabled = enabled
        self.stop_event = threading.Event()
        self.thread = None
        self.errors = []

    def __enter__(self):
        if self.enabled:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            self.thread = threading.Thread(target=self._run, daemon=True)
            self.thread.start()
        return self

    def _run(self):
        with self.path.open('w', newline='') as stream:
            writer = csv.writer(stream)
            writer.writerow(CSV_FIELDS)
            while not self.stop_event.is_set():
                try:
                    now = time.time()
                    for row in query_gpus():
                        writer.writerow([now] + [row[k] for k in FIELDS])
                    stream.flush()
                except (OSError, subprocess.SubprocessError) as exc:
                    self.errors.append(str(exc))
                self.stop_event.wait(1.0)

    def __exit__(self, *args):
        self.stop_event.set()
        if self.thread:
            self.thread.join(timeout=12)


def summarize_gpu_csv(path, start=float('-inf'), end=float('inf')):
    by_gpu = {}
    with Path(path).open() as stream:
        for row in csv.DictReader(stream):
            if not start <= float(row['timestamp']) <= end:
                continue
            values = by_gpu.setdefault(row['uuid'], {'utilization': [], 'memory': []})
            try:
                values['utilization'].append(float(row['utilization_gpu']))
                values['memory'].append(float(row['memory_used_mib']))
            except ValueError:
                raise ValueError('nvidia-smi returned an unavailable numeric utilization/memory field.')
    per_gpu = {uuid: {'mean_utilization': statistics.mean(v['utilization']),
                      'peak_memory_mib': max(v['memory']), 'samples': len(v['utilization'])}
               for uuid, v in by_gpu.items() if v['utilization']}
    return {'per_gpu': per_gpu,
            'min_mean_utilization': min((v['mean_utilization'] for v in per_gpu.values()), default=0),
            'min_samples_per_gpu': min((v['samples'] for v in per_gpu.values()), default=0)}
