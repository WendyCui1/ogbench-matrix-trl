"""CPU-only deterministic RPG actor evaluation; no dataset download or cloud logger."""
from __future__ import annotations

# Set these before any library can initialize a CUDA/JAX context. Environment
# stepping stays on CPU and this process never claims one of the learner's GPUs.
import os
os.environ["JAX_PLATFORMS"] = "cpu"
os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import argparse
import json
from pathlib import Path
import pickle
import time

import numpy as np

from train import atomic_json


def make_actor(payload):
    import jax
    from utils.networks import GCActor
    config = payload["config"]
    if config.get("pe_type", "rpg") != "rpg":
        raise ValueError("Actor-only evaluator supports the experiment's RPG policy only")
    params = (payload["actor_params"] if payload["kind"] == "actor"
              else payload["agent"]["network"]["params"]["modules_actor"])
    const_std = config.get("rpg", {}).get("const_std", config.get("const_std", True))
    model = GCActor(hidden_dims=tuple(config["actor_hidden_dims"]), action_dim=config["action_dim"],
                    layer_norm=config["layer_norm"], state_dependent_std=False, const_std=const_std)
    params = jax.device_put(params)

    @jax.jit
    def actor(observation, goal):
        distribution = model.apply({"params": params}, observation, goal, temperature=0.0)
        return distribution.mode()
    return actor


def evaluate(actor, env, *, episodes, seed):
    """Evaluate every standard OGBench task, retaining terminal success semantics."""
    tasks = env.unwrapped.task_infos
    results = {}
    for task_id, task in enumerate(tasks, 1):
        successes, returns, lengths = [], [], []
        for episode in range(episodes):
            observation, info = env.reset(seed=seed + task_id * 100000 + episode,
                                          options={"task_id": task_id, "render_goal": False})
            goal = info["goal"]
            terminated = truncated = False
            total, length = 0.0, 0
            while not (terminated or truncated):
                action = np.clip(np.asarray(actor(observation, goal)), -1.0, 1.0)
                observation, reward, terminated, truncated, info = env.step(action)
                total += float(reward)
                length += 1
            if "success" in info:
                success = info["success"]
            elif "episode" in info and "success" in info["episode"]:
                success = info["episode"]["success"]
            else:
                raise KeyError("OGBench did not provide terminal success; refusing to invent a metric")
            successes.append(float(success))
            returns.append(total)
            lengths.append(length)
        results[task["task_name"]] = {"success": float(np.mean(successes)), "return": float(np.mean(returns)),
                                       "length": float(np.mean(lengths)), "episodes": episodes}
    return {"tasks": results, "success": float(np.mean([t["success"] for t in results.values()])),
            "return": float(np.mean([t["return"] for t in results.values()])), "num_tasks": len(results)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--snapshot", "--checkpoint", dest="snapshot", required=True)
    parser.add_argument("--env_name", required=True)
    parser.add_argument("--episodes", type=int, default=15)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    if args.episodes < 1:
        parser.error("--episodes must be positive")
    with open(args.snapshot, "rb") as stream:
        payload = pickle.load(stream)
    import jax
    import ogbench  # Registers environments without loading/downloading a dataset.
    if any(d.platform != "cpu" for d in jax.devices()):
        raise RuntimeError("Evaluation must run on CPU")
    env = ogbench.make_env_and_datasets(args.env_name, env_only=True)
    started = time.monotonic()
    try:
        result = evaluate(make_actor(payload), env, episodes=args.episodes, seed=args.seed)
        result.update(step=payload["step"], seed=args.seed, evaluation_seconds=time.monotonic() - started,
                      evaluation_devices=[str(d) for d in jax.devices()])
        atomic_json(args.output, result)
        print(json.dumps(result), flush=True)
    finally:
        env.close()


if __name__ == "__main__":
    main()
