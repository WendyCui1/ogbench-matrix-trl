"""Reproducible single-host, eight-device OGBench training without cloud logging."""
from __future__ import annotations

import argparse
from collections import deque
from contextlib import contextmanager
import importlib
import json
import os
from pathlib import Path
import pickle
import random
import re
import subprocess
import sys
import tempfile
import time

import numpy as np


METHOD_MODULES = {"trl": "agents.trl", "crl": "agents.crl", "dual": "agents.matrix_trl", "transitive": "agents.matrix_trl"}
METHOD_CLASSES = {"trl": "TRLAgent", "crl": "CRLAgent", "dual": "MatrixTRLAgent", "transitive": "MatrixTRLAgent"}


def atomic_write(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(prefix=path.name + ".", suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(fd, "wb") as stream:
            stream.write(data)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def atomic_json(path, data):
    atomic_write(path, json.dumps(data, indent=2, sort_keys=True, allow_nan=False).encode())


def append_json(path, data):
    with open(path, "a", encoding="utf-8") as stream:
        stream.write(json.dumps(data, sort_keys=True, allow_nan=False) + "\n")


def save_checkpoint(path, agent, step, config, example_batch, *, extra=None):
    """Atomic trusted-local checkpoint: optimizer, target network and all RNG state."""
    import flax.serialization
    import jax
    payload = {"version": 1, "kind": "training", "step": int(step), "config": config,
               "example_batch": jax.device_get(example_batch),
               "agent": jax.device_get(flax.serialization.to_state_dict(agent)),
               "numpy_rng": np.random.get_state(), "python_rng": random.getstate(), "extra": extra or {}}
    atomic_write(path, pickle.dumps(payload, protocol=pickle.HIGHEST_PROTOCOL))


def load_checkpoint(path, template, *, restore_rng=True):
    import flax.serialization
    with open(path, "rb") as stream:
        payload = pickle.load(stream)
    if payload.get("version") != 1 or payload.get("kind") != "training":
        raise ValueError("Not a resumable runtime checkpoint")
    agent = flax.serialization.from_state_dict(template, payload["agent"])
    if restore_rng:
        np.random.set_state(payload["numpy_rng"])
        random.setstate(payload["python_rng"])
    return agent, payload


def discover_datasets(directory, env_name):
    """Never let the OGBench loader fall back to an implicit network download."""
    directory = Path(directory).expanduser().resolve()
    paths = sorted(p for p in directory.glob(f"{env_name}*.npz") if not p.stem.endswith("-val"))
    if not paths:
        raise FileNotFoundError(f"No local {env_name}*.npz training files in {directory}; stage datasets first")
    for path in paths:
        val = path.with_name(path.stem + "-val.npz")
        if not val.is_file():
            raise FileNotFoundError(f"Missing local validation dataset: {val}")
    return paths


@contextmanager
def run_lock(output_dir, resume):
    """Prevent two learners writing one run and accidental destructive restarts."""
    import fcntl
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    with open(output_dir / ".run.lock", "a") as lock:
        try:
            fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise RuntimeError(f"Another learner is using {output_dir}") from exc
        # The benchmark supervisor opens these logs before launching us.
        sidecars = {".run.lock", "console.log", "gpu.csv"}
        existing = [p for p in output_dir.iterdir()
                    if p.name not in sidecars and re.fullmatch(r"gpu_[0-9]+\.csv", p.name) is None]
        if existing and not resume:
            raise FileExistsError(f"Run directory is not empty: {output_dir}; use --resume or a new output directory")
        if resume and not (output_dir / "checkpoint.pkl").is_file():
            raise FileNotFoundError(f"--resume requires {output_dir / 'checkpoint.pkl'}")
        yield


def build_config(args):
    module = importlib.import_module(METHOD_MODULES[args.method])
    config = module.get_config()
    config["batch_size"] = args.batch_size
    config["actor_hidden_dims"] = (args.width,) * args.depth
    config["value_hidden_dims"] = (args.width,) * args.depth
    for key in ("optimizer", "muon_lr", "aux_lr", "muon_momentum", "muon_ns_steps",
                "muon_ns_dtype", "weight_decay"):
        config[key] = getattr(args, key)
    config["lr"] = args.adam_lr
    if "pe_type" in config:
        # All comparisons use the same RPG actor; flow rejection would add a
        # critic-dependent evaluation policy and confound the critic ablation.
        config["pe_type"] = "rpg"
        config["rpg"]["alpha"] = args.actor_bc_weight
    elif "alpha" in config:
        config["alpha"] = args.actor_bc_weight
    if "latent_dim" in config:
        config["latent_dim"] = args.latent_dim
    if args.method in ("dual", "transitive"):
        for key in ("num_bridges", "bridge_block_size", "matrix_goal_count", "goal_block_size"):
            config[key] = getattr(args, key)
        config["consistency_weight"] = args.consistency_weight if args.method == "transitive" else 0.0
        config["ground_consecutive"] = True
    return getattr(module, METHOD_CLASSES[args.method]), config


def optimizer_audit(params, config):
    """Record actual tensor groups, including ensemble biases and frozen teachers."""
    import jax
    from utils.optimizers import parameter_labels
    labels = parameter_labels(params, config)
    groups = {}
    for (path, parameter), label in zip(jax.tree_util.tree_flatten_with_path(params)[0],
                                       jax.tree_util.tree_leaves(labels)):
        group = groups.setdefault(label, {"parameters": 0, "tensors": []})
        group["parameters"] += int(np.prod(parameter.shape))
        group["tensors"].append({"path": jax.tree_util.keystr(path), "shape": list(parameter.shape)})
    return {"optimizer": config["optimizer"], "groups": groups}


class AsyncEvaluator:
    """One CPU worker at a time; queue every snapshot and drain before success."""
    def __init__(self, output, args, *, resume_step=None, expected_steps=()):
        self.output, self.args = Path(output), args
        self.pending, self.process, self.log = deque(), None, None
        self.current = None
        self.scheduled, self.logged = set(), set()
        metrics = self.output / "metrics.jsonl"
        if metrics.exists():
            for line in metrics.read_text().splitlines():
                record = json.loads(line)
                if record.get("type") == "evaluation":
                    self.logged.add(record["step"])
        if resume_step is not None:
            folder = self.output / "eval"
            results, snapshots = {}, {}
            for pattern, destination in (("step_*.json", results), ("snapshot_*.pkl", snapshots)):
                for path in sorted(folder.glob(pattern)):
                    step = int(path.stem.rsplit("_", 1)[1])
                    if step > resume_step:
                        path.unlink()  # We rolled back to an earlier optimizer checkpoint.
                    else:
                        destination[step] = path
            for step, path in sorted(results.items()):
                result = self._read_result(path, step)
                self._record_result(result)
                self.scheduled.add(step)
            for step, path in sorted(snapshots.items()):
                if step in results:
                    path.unlink()
                    continue
                with open(path, "rb") as stream:
                    payload = pickle.load(stream)
                if payload.get("version") != 1 or payload.get("kind") != "actor" or payload.get("step") != step:
                    raise ValueError(f"Invalid pending evaluation snapshot: {path}")
                self.pending.append((path, step))
                self.scheduled.add(step)
            for step in expected_steps:
                # The current checkpoint can recreate its own actor snapshot;
                # historical missing weights cannot be recovered truthfully.
                if step < resume_step and step not in self.scheduled:
                    raise FileNotFoundError(f"Missing evaluation snapshot/result for step {step}")

    @staticmethod
    def _read_result(path, step):
        result = json.loads(Path(path).read_text())
        if result.get("step") != step or not result.get("tasks") or not np.isfinite(result.get("success", np.nan)):
            raise ValueError(f"Incomplete evaluation result: {path}")
        if any(task.get("episodes", 0) < 1 for task in result["tasks"].values()):
            raise ValueError(f"Incomplete task episodes in {path}")
        return result

    def _record_result(self, result):
        if result["step"] not in self.logged:
            append_json(self.output / "metrics.jsonl", {"type": "evaluation", **result})
            self.logged.add(result["step"])

    def enqueue(self, agent, step, config):
        import jax
        if step in self.scheduled:
            return
        folder = self.output / "eval"
        folder.mkdir(exist_ok=True)
        snapshot = folder / f"snapshot_{step:09d}.pkl"
        # The RPG/CRL deterministic evaluation policy needs only actor weights.
        # No critic or optimizer is copied to the worker.
        payload = {"version": 1, "kind": "actor", "step": step, "config": config,
                   "actor_params": jax.device_get(agent.network.params["modules_actor"])}
        atomic_write(snapshot, pickle.dumps(payload, protocol=pickle.HIGHEST_PROTOCOL))
        self.pending.append((snapshot, step))
        self.scheduled.add(step)
        self.poll()

    def poll(self):
        if self.process is not None:
            code = self.process.poll()
            if code is None:
                return
            self.log.close()
            snapshot, step = self.current
            self.process = self.log = None
            if code:
                raise RuntimeError(f"CPU evaluation failed at step {step}; inspect eval/step_{step:09d}.log")
            result_path = self.output / "eval" / f"step_{step:09d}.json"
            result = self._read_result(result_path, step)
            self._record_result(result)
            snapshot.unlink()
        if self.pending:
            self.current = self.pending.popleft()
            snapshot, step = self.current
            self.log = open(self.output / "eval" / f"step_{step:09d}.log", "w")
            env = dict(os.environ, JAX_PLATFORMS="cpu", CUDA_VISIBLE_DEVICES="", OMP_NUM_THREADS="1",
                       OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1",
                       XLA_FLAGS="--xla_force_host_platform_device_count=1 --xla_cpu_multi_thread_eigen=false")
            if sys.platform.startswith("linux"):
                env.setdefault("MUJOCO_GL", "egl")
            command = [sys.executable, str(Path(__file__).with_name("evaluate_checkpoint.py")),
                       "--snapshot", str(snapshot), "--env_name", self.args.env_name,
                       "--episodes", str(self.args.eval_episodes), "--seed", str(self.args.seed),
                       "--output", str(self.output / "eval" / f"step_{step:09d}.json")]
            self.process = subprocess.Popen(command, env=env, stdout=self.log, stderr=subprocess.STDOUT)

    def finish(self):
        while self.pending or self.process is not None:
            self.poll()
            if self.process is not None:
                try:
                    self.process.wait(timeout=1)
                except subprocess.TimeoutExpired:
                    pass

    def abort(self):
        if self.process is not None and self.process.poll() is None:
            self.process.terminate()
            try:
                self.process.wait(timeout=10)
            except subprocess.TimeoutExpired:
                self.process.kill()
                self.process.wait()
        if self.log is not None:
            self.log.close()


def parser():
    result = argparse.ArgumentParser(description=__doc__)
    result.add_argument("--method", choices=METHOD_MODULES, required=True)
    result.add_argument("--env_name", required=True)
    result.add_argument("--dataset_dir", required=True)
    result.add_argument("--output_dir", required=True)
    result.add_argument("--seed", type=int, default=0)
    defaults = {"steps": 1000000, "batch_size": 1024, "width": 1024, "depth": 4, "latent_dim": 256,
                "num_bridges": 128, "bridge_block_size": 32, "matrix_goal_count": 256, "goal_block_size": 32,
                "mesh_data": 4, "mesh_model": 2, "eval_interval": 50000, "eval_episodes": 15,
                "checkpoint_interval": 50000, "log_interval": 100, "benchmark_steps": 0, "warmup_steps": 5,
                "dataset_replace_interval": 1000}
    for key, default in defaults.items():
        result.add_argument("--" + key, type=int, default=default)
    result.add_argument("--consistency_weight", type=float, default=0.1)
    result.add_argument("--actor_bc_weight", type=float, default=1.0)
    result.add_argument("--optimizer", choices=("muon", "adam"), default="muon")
    result.add_argument("--muon_lr", type=float, default=0.02)
    result.add_argument("--aux_lr", type=float, default=3e-4)
    result.add_argument("--adam_lr", type=float, default=3e-4)
    result.add_argument("--muon_momentum", type=float, default=0.95)
    result.add_argument("--muon_ns_steps", type=int, default=5)
    result.add_argument("--muon_ns_dtype", choices=("bfloat16", "float32"), default="bfloat16")
    result.add_argument("--weight_decay", type=float, default=0.0)
    result.add_argument("--resume", action="store_true")
    result.add_argument("--allow_cpu", action="store_true")
    return result


def validate_arguments(args):
    if (args.mesh_data, args.mesh_model) not in ((8, 1), (4, 2)):
        raise ValueError("Only data8/model1 and data4/model2 eight-device meshes are supported")
    for key in ("steps", "batch_size", "width", "depth", "latent_dim", "num_bridges", "bridge_block_size",
                "matrix_goal_count", "goal_block_size", "eval_episodes", "log_interval"):
        if getattr(args, key) <= 0:
            raise ValueError(f"--{key} must be positive")
    for key in ("eval_interval", "checkpoint_interval", "benchmark_steps", "warmup_steps", "dataset_replace_interval"):
        if getattr(args, key) < 0:
            raise ValueError(f"--{key} cannot be negative")
    if not np.isfinite(args.actor_bc_weight) or args.actor_bc_weight < 0:
        raise ValueError("--actor_bc_weight must be finite and nonnegative")
    if not np.isfinite(args.consistency_weight) or args.consistency_weight < 0:
        raise ValueError("--consistency_weight must be finite and nonnegative")
    if args.batch_size % args.mesh_data:
        raise ValueError("--batch_size must be divisible by --mesh_data")
    if args.method in ("dual", "transitive") and args.matrix_goal_count > args.batch_size:
        raise ValueError("--matrix_goal_count cannot exceed --batch_size")
    for key in ("muon_lr", "aux_lr", "adam_lr"):
        if not np.isfinite(getattr(args, key)) or getattr(args, key) <= 0:
            raise ValueError(f"--{key} must be finite and positive")
    if not np.isfinite(args.muon_momentum) or not 0 <= args.muon_momentum < 1:
        raise ValueError("--muon_momentum must lie in [0, 1)")
    if args.muon_ns_steps < 1:
        raise ValueError("--muon_ns_steps must be positive")
    if not np.isfinite(args.weight_decay) or args.weight_decay < 0:
        raise ValueError("--weight_decay must be finite and nonnegative")


def run(args):
    import jax
    import jax.numpy as jnp
    from envs.env_utils import make_env_and_datasets
    from utils.datasets import GCDataset
    from utils.distributed import create_mesh, place_state, place_batch, compile_update, placement_audit
    from utils.matrix_dataset import MatrixGCDataset

    mesh = create_mesh(args.mesh_data, args.mesh_model, allow_cpu=args.allow_cpu)
    paths = discover_datasets(args.dataset_dir, args.env_name)
    output = Path(args.output_dir).expanduser().resolve()
    with run_lock(output, args.resume):
        random.seed(args.seed)
        np.random.seed(args.seed)
        cls, config = build_config(args)
        data_index = 0
        if args.resume:
            with open(output / "checkpoint.pkl", "rb") as stream:
                previous = pickle.load(stream)
            data_index = int(previous["extra"]["dataset_index"])
        if data_index >= len(paths):
            raise ValueError("Resume dataset index exceeds available local shards")
        dataset_manifest = [{"path": str(p), "size": p.stat().st_size, "mtime_ns": p.stat().st_mtime_ns,
                             "val_size": p.with_name(p.stem + "-val.npz").stat().st_size,
                             "val_mtime_ns": p.with_name(p.stem + "-val.npz").stat().st_mtime_ns} for p in paths]
        env, raw, _ = make_env_and_datasets(args.env_name, dataset_path=str(paths[data_index]))
        sampler_type = MatrixGCDataset if args.method in ("dual", "transitive") else GCDataset
        dataset = sampler_type(raw, config)
        example = dataset.sample(1)
        config["action_dim"] = example["actions"].shape[-1]
        agent = cls.create(args.seed, example, config)
        config_dict = config.to_dict()
        config_json = json.loads(json.dumps(config_dict))
        start_step = 0
        previous_elapsed = 0.0
        if args.resume:
            old_manifest = json.loads((output / "config.json").read_text())
            if old_manifest["agent"] != config_json or old_manifest["datasets"] != dataset_manifest:
                raise ValueError("Resume config or dataset files differ from the saved run")
            for key in ("env_name", "method", "seed", "dataset_replace_interval", "mesh_data", "mesh_model", "eval_episodes"):
                if old_manifest["arguments"][key] != getattr(args, key):
                    raise ValueError(f"Cannot resume with changed {key}")
            agent, previous = load_checkpoint(output / "checkpoint.pkl", agent)
            start_step = previous["step"]
            previous_elapsed = float(previous.get("extra", {}).get("training_seconds", 0.0))
            # Drop uncheckpointed trailing metrics after an interrupted run.
            metrics_path = output / "metrics.jsonl"
            if metrics_path.exists():
                retained = []
                for line in metrics_path.read_text().splitlines():
                    try:
                        record = json.loads(line)
                    except json.JSONDecodeError:
                        continue  # A process may have died halfway through its final line.
                    if record.get("step", 0) <= start_step:
                        retained.append(json.dumps(record))
                atomic_write(metrics_path, ("\n".join(retained) + "\n").encode())
        if start_step > args.steps and not args.benchmark_steps:
            raise ValueError(f"Checkpoint is already beyond --steps at step {start_step}")
        manifest = {"arguments": vars(args), "agent": config_json, "datasets": dataset_manifest,
                    "jax_version": jax.__version__, "device_kinds": [d.device_kind for d in jax.devices()]}
        atomic_json(output / "config.json", manifest)
        atomic_json(output / "optimizer_audit.json", optimizer_audit(agent.network.params, config_json))
        atomic_json(output / "status.json", {"status": "running", "step": start_step, "pid": os.getpid()})
        agent = place_state(agent, mesh)
        expected_evals = previous.get("extra", {}).get("evaluation_steps", []) if args.resume else []
        evaluator = AsyncEvaluator(output, args, resume_step=start_step if args.resume else None,
                                   expected_steps=expected_evals)
        if start_step == args.steps and not args.benchmark_steps:
            try:
                if args.eval_interval:
                    evaluator.enqueue(agent, start_step, config_json)
                evaluator.finish()
                atomic_json(output / "status.json", {"status": "complete", "step": start_step,
                            "training_seconds": previous_elapsed, "evaluations_complete": True})
            finally:
                evaluator.abort()
                env.close()
            return
        first_batch = place_batch(dataset.sample(args.batch_size), mesh)

        def update(a, b):
            new_agent, info = a.update(b)
            # Some upstream diagnostics are BxB logits. Reduce on device before
            # replication/logging, rather than gather giant arrays to the host.
            return new_agent, jax.tree_util.tree_map(lambda x: jnp.mean(x), info)

        step_fn = compile_update(update, agent, first_batch, mesh)
        warmup = jax.tree_util.tree_map(lambda x: x.copy(), agent)
        for _ in range(max(1, args.warmup_steps)):
            warmup, _ = step_fn(warmup, first_batch)
        jax.block_until_ready(warmup)
        audit = placement_audit(warmup, first_batch, mesh)
        audit["all_devices_used"] = True
        atomic_json(output / "device_audit.json", audit)
        del warmup
        started = last_log = time.monotonic()
        last_log_step = start_step
        epoch_started = time.time()
        limit = start_step + args.benchmark_steps if args.benchmark_steps else args.steps
        step = start_step
        try:
            for step in range(start_step + 1, limit + 1):
                batch = first_batch if step == start_step + 1 else place_batch(dataset.sample(args.batch_size), mesh)
                agent, info = step_fn(agent, batch)
                if step % args.log_interval == 0 or step == limit:
                    jax.block_until_ready(agent)
                    now = time.monotonic()
                    metrics = {"type": "training", "step": step, "training_seconds": previous_elapsed + now - started,
                               "updates_per_second": (step - last_log_step) / (now - last_log),
                               "samples_per_second": args.batch_size * (step - last_log_step) / (now - last_log),
                               **{"train/" + k: float(v) for k, v in jax.device_get(info).items()}}
                    if not all(np.isfinite(v) for v in metrics.values() if isinstance(v, (float, int))):
                        raise FloatingPointError(f"Nonfinite training metrics at step {step}")
                    append_json(output / "metrics.jsonl", metrics)
                    print(json.dumps(metrics), flush=True)
                    last_log, last_log_step = now, step
                if not args.benchmark_steps:
                    evaluator.poll()
                    if args.eval_interval and (step % args.eval_interval == 0 or step == limit):
                        evaluator.enqueue(agent, step, config_json)
                if args.dataset_replace_interval and step % args.dataset_replace_interval == 0 and len(paths) > 1:
                    data_index = (data_index + 1) % len(paths)
                    raw, _ = make_env_and_datasets(args.env_name, dataset_path=str(paths[data_index]),
                                                   dataset_only=True, cur_env=env)
                    dataset = sampler_type(raw, config)
                # Save AFTER switching the dataset: resumption must sample from
                # exactly the shard an uninterrupted next step would use.
                if not args.benchmark_steps and args.checkpoint_interval and step % args.checkpoint_interval == 0:
                    save_checkpoint(output / "checkpoint.pkl", agent, step, config_dict, example,
                                    extra={"dataset_index": data_index, "training_seconds": previous_elapsed + time.monotonic() - started,
                                           "evaluation_steps": sorted(evaluator.scheduled)})
            jax.block_until_ready(agent)
            ended = time.monotonic()
            epoch_ended = time.time()
            final_audit = placement_audit(agent, batch, mesh)
            final_audit["all_devices_used"] = True
            atomic_json(output / "device_audit.json", final_audit)
            if args.benchmark_steps:
                atomic_json(output / "benchmark.json", {"warmup_steps": max(1, args.warmup_steps),
                            "benchmark_steps": args.benchmark_steps, "seconds": ended - started,
                            "updates_per_second": args.benchmark_steps / (ended - started),
                            "samples_per_second": args.batch_size * args.benchmark_steps / (ended - started),
                            "batch_size": args.batch_size, "device_count": 8, "mesh": dict(mesh.shape),
                            "measurement_start_time": epoch_started, "measurement_end_time": epoch_ended})
            else:
                save_checkpoint(output / "checkpoint.pkl", agent, step, config_dict, example,
                                extra={"dataset_index": data_index, "training_seconds": previous_elapsed + time.monotonic() - started,
                                           "evaluation_steps": sorted(evaluator.scheduled)})
                evaluator.finish()
            atomic_json(output / "status.json", {"status": "complete", "step": step,
                        "training_seconds": previous_elapsed + ended - started, "evaluations_complete": not args.benchmark_steps})
        except BaseException as error:
            evaluator.abort()
            atomic_json(output / "status.json", {"status": "failed", "step": step, "error": repr(error)})
            raise
        finally:
            env.close()


def main():
    args = parser().parse_args()
    validate_arguments(args)
    try:
        run(args)
    except BaseException as error:
        status_path = Path(args.output_dir).expanduser() / "status.json"
        if status_path.exists():
            status = json.loads(status_path.read_text())
            if status.get("status") == "running" and status.get("pid") == os.getpid():
                atomic_json(status_path, {**status, "status": "failed", "error": repr(error)})
        raise


if __name__ == "__main__":
    main()
