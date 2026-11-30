"""Regressions for exact resumption and shared eight-device updates."""
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]


def test_checkpoint_restores_optimizer_and_sampling_rng(tmp_path):
    import jax.numpy as jnp
    import flax.struct
    from train import load_checkpoint, save_checkpoint

    @flax.struct.dataclass
    class State:
        params: object
        opt_state: object
        rng: object

    state = State(jnp.array([3.0]), {"momentum": jnp.array([9.0])}, jnp.array([1, 2], dtype="uint32"))
    np.random.seed(42)
    path = tmp_path / "checkpoint.pkl"
    save_checkpoint(path, state, 17, {"seed": 4}, {"shape": [2]}, extra={"dataset_index": 2})
    expected = np.random.randint(100000, size=10)
    changed = state.replace(opt_state={"momentum": jnp.zeros(1)})
    restored, payload = load_checkpoint(path, changed)
    np.testing.assert_array_equal(restored.opt_state["momentum"], [9.0])
    np.testing.assert_array_equal(np.random.randint(100000, size=10), expected)
    assert payload["step"] == 17
    assert payload["extra"]["dataset_index"] == 2
    assert not list(tmp_path.glob("*.tmp"))


def test_dataset_selection_requires_explicit_matching_local_files(tmp_path):
    from train import discover_datasets
    (tmp_path / "unrelated.npz").touch()
    with pytest.raises(FileNotFoundError):
        discover_datasets(tmp_path, "antmaze-large-navigate-v0")
    (tmp_path / "antmaze-large-navigate-v0.npz").touch()
    with pytest.raises(FileNotFoundError, match="validation"):
        discover_datasets(tmp_path, "antmaze-large-navigate-v0")
    (tmp_path / "antmaze-large-navigate-v0-val.npz").touch()
    paths = discover_datasets(tmp_path, "antmaze-large-navigate-v0")
    assert len(paths) == 1


def test_eight_device_update_matches_one_device(tmp_path):
    script = r'''
import json
import jax
import jax.numpy as jnp
import numpy as np
from utils.distributed import create_mesh, place_state, place_batch, compile_update, placement_audit
mesh = create_mesh(4, 2, allow_cpu=True)
state = {"params": jnp.arange(32, dtype=jnp.float32).reshape(4, 8) / 30,
         "momentum": jnp.zeros((4, 8)), "step": jnp.array(0)}
batch = {"observations": jnp.arange(64, dtype=jnp.float32).reshape(16, 4) / 50,
         "targets": jnp.ones((16, 8)), "bridge_observations": jnp.ones((3, 4))}
def update(s, b):
    loss, grad = jax.value_and_grad(lambda p: jnp.mean((b["observations"] @ p - b["targets"])**2))(s["params"])
    m = 0.9 * s["momentum"] + grad
    return {"params": s["params"] - 0.01 * m, "momentum": m, "step": s["step"] + 1}, {"loss": loss}
expected, _ = jax.jit(update)(state, batch)
s = place_state(state, mesh)
b = place_batch(batch, mesh)
step = compile_update(update, s, b, mesh)
actual, _ = step(s, b)
jax.block_until_ready(actual)
np.testing.assert_allclose(actual["params"], expected["params"], rtol=1e-6, atol=1e-6)
np.testing.assert_allclose(actual["momentum"], expected["momentum"], rtol=1e-6, atol=1e-6)
audit = placement_audit(actual, b, mesh)
assert audit["device_count"] == 8
assert audit["model_sharded_leaf_count"] >= 2
assert audit["data_sharded_leaf_count"] >= 2
assert b["bridge_observations"].sharding.is_fully_replicated
assert len(actual["params"].addressable_shards) == 8
print(json.dumps(audit))
'''
    env = dict(os.environ, JAX_PLATFORMS="cpu", XLA_FLAGS="--xla_force_host_platform_device_count=8")
    result = subprocess.run([sys.executable, "-c", script], cwd=ROOT, env=env, text=True, capture_output=True, timeout=180)
    assert result.returncode == 0, result.stdout + result.stderr
    assert '"device_count": 8' in result.stdout


def test_matrix_agent_global_loss_is_unchanged_by_eight_device_sharding():
    """Catch accidental per-replica goal pools or missing model-gradient reductions."""
    script = r'''
import jax
import numpy as np
from agents.matrix_trl import MatrixTRLAgent, get_config
from utils.datasets import Dataset
from utils.matrix_dataset import MatrixGCDataset
from utils.distributed import create_mesh, place_state, place_batch, compile_update
np.random.seed(123)
n = 64
terminals = np.zeros(n, dtype=np.float32)
terminals[[31, 63]] = 1
raw = Dataset.create(observations=np.random.normal(size=(n, 4)).astype(np.float32),
                     actions=np.random.uniform(-1, 1, size=(n, 2)).astype(np.float32),
                     terminals=terminals, valids=1-terminals)
cfg = get_config()
cfg.pe_type = "rpg"  # The runtime fixes the same actor for all critic comparisons.
cfg.actor_hidden_dims = (16, 16)
cfg.value_hidden_dims = (16, 16)
cfg.latent_dim = 8
cfg.batch_size = 16
cfg.num_bridges = 8
cfg.matrix_goal_count = 8
cfg.goal_block_size = 4
cfg.bridge_block_size = 4
cfg.consistency_weight = 0.1
sampler = MatrixGCDataset(raw, cfg)
batch = sampler.sample(16)
agent = MatrixTRLAgent.create(0, batch, cfg)
def update(a, b):
    a, info = a.update(b)
    return a, jax.tree_util.tree_map(jax.numpy.mean, info)
expected, expected_info = jax.jit(update)(agent, batch)
mesh = create_mesh(4, 2, allow_cpu=True)
state, sharded_batch = place_state(agent, mesh), place_batch(batch, mesh)
actual, actual_info = compile_update(update, state, sharded_batch, mesh)(state, sharded_batch)
jax.block_until_ready(actual)
for want, got in zip(jax.tree_util.tree_leaves(expected), jax.tree_util.tree_leaves(actual)):
    np.testing.assert_allclose(got, want, rtol=2e-4, atol=2e-6)
for key in expected_info:
    np.testing.assert_allclose(actual_info[key], expected_info[key], rtol=2e-4, atol=2e-6, err_msg=key)
print("global matrix update matches")
'''
    env = dict(os.environ, JAX_PLATFORMS="cpu", XLA_FLAGS="--xla_force_host_platform_device_count=8")
    result = subprocess.run([sys.executable, "-c", script], cwd=ROOT, env=env, text=True, capture_output=True, timeout=240)
    assert result.returncode == 0, result.stdout + result.stderr


def test_run_lock_allows_monitor_logs_but_rejects_existing_run(tmp_path):
    from train import run_lock
    (tmp_path / "console.log").write_text("")
    (tmp_path / "gpu.csv").write_text("timestamp,index\n")
    (tmp_path / "gpu_123456789.csv").write_text("timestamp,index\n")
    with run_lock(tmp_path, resume=False):
        with pytest.raises(RuntimeError, match="Another learner"):
            with run_lock(tmp_path, resume=False):
                pass
    (tmp_path / "config.json").write_text("{}")
    with pytest.raises(FileExistsError):
        with run_lock(tmp_path, resume=False):
            pass


def test_actor_only_snapshot_matches_training_policy():
    import jax
    from agents.matrix_trl import MatrixTRLAgent, get_config
    from evaluate_checkpoint import make_actor
    cfg = get_config()
    cfg.pe_type = "rpg"
    cfg.actor_hidden_dims = (8, 8)
    cfg.value_hidden_dims = (8, 8)
    cfg.latent_dim = 8
    cfg.matrix_goal_count = 4
    example = {"observations": np.ones((4, 4), np.float32), "actor_goals": np.zeros((4, 4), np.float32),
               "actions": np.ones((4, 2), np.float32)}
    example["value_goals"] = example["actor_goals"]
    agent = MatrixTRLAgent.create(0, example, cfg)
    actor = make_actor({"kind": "actor", "config": agent.config,
                        "actor_params": jax.device_get(agent.network.params["modules_actor"])})
    expected = agent.sample_actions(example["observations"], example["actor_goals"],
                                    seed=jax.random.PRNGKey(42), temperature=0.0)
    np.testing.assert_allclose(actor(example["observations"], example["actor_goals"]), expected, atol=1e-7)


def test_async_eval_resume_recovers_pending_and_deduplicates_completed(tmp_path):
    import json
    import pickle
    from types import SimpleNamespace
    from train import AsyncEvaluator
    folder = tmp_path / "eval"
    folder.mkdir()
    for step in (5, 10, 15):
        (folder / f"snapshot_{step:09d}.pkl").write_bytes(pickle.dumps({"version": 1, "kind": "actor", "step": step}))
    result = {"step": 5, "success": 0.5, "tasks": {"task": {"episodes": 1, "success": 0.5}}}
    (folder / "step_000000005.json").write_text(json.dumps(result))
    (folder / "step_000000015.json").write_text(json.dumps({**result, "step": 15}))
    (tmp_path / "metrics.jsonl").write_text(json.dumps({"type": "evaluation", **result}) + "\n")
    evaluator = AsyncEvaluator(tmp_path, SimpleNamespace(), resume_step=10, expected_steps=[5, 10])
    assert [step for _, step in evaluator.pending] == [10]
    assert evaluator.scheduled == {5, 10}
    assert not (folder / "snapshot_000000005.pkl").exists()
    assert not (folder / "snapshot_000000015.pkl").exists()
    assert not (folder / "step_000000015.json").exists()
    assert len((tmp_path / "metrics.jsonl").read_text().splitlines()) == 1


def test_async_eval_resume_rejects_lost_historical_snapshot(tmp_path):
    from types import SimpleNamespace
    from train import AsyncEvaluator
    with pytest.raises(FileNotFoundError, match="step 5"):
        AsyncEvaluator(tmp_path, SimpleNamespace(), resume_step=10, expected_steps=[5, 10])


def test_runtime_matches_actor_bc_weight_across_critics():
    from train import parser, build_config
    for method in ("trl", "crl", "dual", "transitive"):
        args = parser().parse_args(["--method", method, "--env_name", "antmaze-large-navigate-v0",
                                    "--dataset_dir", "/tmp/data", "--output_dir", "/tmp/run",
                                    "--actor_bc_weight", "0.17"])
        _, config = build_config(args)
        assert (config["alpha"] if method == "crl" else config["rpg"]["alpha"]) == 0.17
        if method != "crl":
            assert config["pe_type"] == "rpg"
