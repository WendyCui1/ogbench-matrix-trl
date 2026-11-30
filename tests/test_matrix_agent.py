"""Numerical contracts for the experimental all-pairs transitive critic."""

import importlib
import importlib.util

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from agents.trl import TRLAgent


def matrix_module():
    assert importlib.util.find_spec("agents.matrix_trl"), "matrix TRL implementation is missing"
    return importlib.import_module("agents.matrix_trl")


def tiny_batch():
    observations = jnp.array([[0., 1.], [1., 2.], [2., 0.]])
    return dict(
        observations=observations,
        actions=jnp.array([[0.1], [-0.2], [0.3]]),
        actor_goals=observations[::-1],
        value_goals=observations[::-1],
        value_midpoint_goals=observations + 0.2,
        value_midpoint_observations=observations + 0.2,
        value_midpoint_actions=jnp.array([[0.2], [0.1], [-0.1]]),
        value_midpoint_offsets=jnp.array([1, 2, 1]),
        value_offsets=jnp.array([3, 4, 2]),
        sample_indices=jnp.array([0, 1, 10]),
        value_goal_indices=jnp.array([3, 5, 12]),
        trajectory_ids=jnp.array([0, 0, 1]),
        bridge_observations=jnp.array([[0.5, 1.], [1.5, 0.], [2., 1.]]),
        bridge_goals=jnp.array([[0.5, 1.], [1.5, 0.], [2., 1.]]),
        bridge_actions=jnp.array([[0.0], [0.1], [-0.1]]),
        bridge_indices=jnp.array([1, 2, 11]),
        bridge_trajectory_ids=jnp.array([0, 0, 1]),
    )


def tiny_agent(weight=1., **overrides):
    module = matrix_module()
    config = module.get_config()
    config.update(dict(actor_hidden_dims=(8,), value_hidden_dims=(8,), latent_dim=4,
                       batch_size=3, num_bridges=3, bridge_block_size=2,
                       matrix_goal_count=3, goal_block_size=2,
                       consistency_weight=weight, pe_type="rpg", **overrides))
    return module.MatrixTRLAgent.create(3, tiny_batch(), config)


def test_tiled_target_matches_independent_scalar_reference_and_masks():
    # A missing legwise minimum, endpoint mask, or final partial tile changes this reference.
    module = matrix_module()
    rng = np.random.default_rng(6)
    embeddings = [rng.normal(size=shape).astype(np.float32)
                  for shape in [(2, 3, 4), (2, 4, 4), (2, 5, 4), (2, 5, 4)]]
    starts = np.array([0, 4, 10])
    goals = np.array([4, 6, 13, 0])
    start_traj = np.array([0, 0, 1])
    goal_traj = np.array([0, 0, 1, 0])
    bridges = np.array([0, 1, 3, 5, 11])
    bridge_traj = np.array([0, 0, 0, 0, 1])
    want = np.zeros((3, 4), np.float32)
    valid = np.zeros((3, 4), bool)
    for i in range(3):
        for j in range(4):
            for k in range(5):
                if (start_traj[i] == goal_traj[j] == bridge_traj[k]
                        and starts[i] < bridges[k] < goals[j]):
                    first = min(1 / (1 + np.exp(-np.dot(embeddings[0][e, i], embeddings[3][e, k]) / 2))
                                for e in range(2))
                    second = min(1 / (1 + np.exp(-np.dot(embeddings[2][e, k], embeddings[1][e, j]) / 2))
                                 for e in range(2))
                    want[i, j] = max(want[i, j], first * second)
                    valid[i, j] = True
    args = (*map(jnp.asarray, embeddings), starts, goals, start_traj, goal_traj, bridges, bridge_traj)
    for block_size in (1, 2, 8):
        actual, support = module.tiled_bridge_targets(*args, block_size=block_size,
                                                     discount=0.9, ground_consecutive=False)
        np.testing.assert_allclose(actual, want, atol=1e-7)
        np.testing.assert_array_equal(support, valid)


def test_grounded_adjacent_legs_and_strict_endpoints():
    module = matrix_module()
    zero = jnp.zeros((2, 1, 4))
    target, support = module.tiled_bridge_targets(
        zero, jnp.zeros((2, 3, 4)), zero, zero,
        jnp.array([0]), jnp.array([2, 3, 1]), jnp.array([7]), jnp.array([7, 7, 7]),
        jnp.array([1]), jnp.array([7]), block_size=2, discount=0.9,
        ground_consecutive=True)
    np.testing.assert_allclose(target, [[0.81, 0.45, 0.]], atol=1e-7)
    np.testing.assert_array_equal(support, [[True, True, False]])


def test_bridge_target_has_no_gradient_and_empty_bank_is_supported():
    module = matrix_module()
    zero = jnp.zeros((2, 1, 4))
    def target_sum(x):
        return module.tiled_bridge_targets(
            x, zero + 1, zero + 1, zero + 1,
            jnp.array([0]), jnp.array([4]), jnp.array([0]), jnp.array([0]),
            jnp.array([2]), jnp.array([0]), block_size=2, discount=0.9,
            ground_consecutive=False)[0].sum()
    np.testing.assert_array_equal(jax.grad(target_sum)(zero), np.zeros_like(zero))
    target, support = module.tiled_bridge_targets(
        zero, zero, zero[:, :0], zero[:, :0], jnp.array([0]), jnp.array([4]),
        jnp.array([0]), jnp.array([0]), jnp.array([], dtype=int),
        jnp.array([], dtype=int), block_size=2, discount=0.9)
    np.testing.assert_array_equal(target, [[0.]])
    assert not support.any()


def test_zero_weight_matches_upstream_loss_without_bridge_arrays():
    agent = tiny_agent(weight=0.)
    batch = {key: value for key, value in tiny_batch().items()
             if not key.startswith("bridge_")}
    expected, _ = TRLAgent.critic_loss(agent, batch, agent.network.params)
    actual, info = agent.critic_loss(batch, agent.network.params)
    np.testing.assert_allclose(actual, expected, rtol=1e-6)
    assert all(np.ndim(value) == 0 for value in info.values())


def test_goal_tiling_and_padding_preserve_all_pairs_loss_and_update():
    agent = tiny_agent()
    batch = tiny_batch()
    loss, info = agent.consistency_loss(batch, agent.network.params)
    # Five pairs have a bridge: starts 0/1 to goals 3/5, and start 10 to goal 12.
    np.testing.assert_allclose(info["valid_pairs"], 5.)
    config = agent.config.copy({"goal_block_size": 8, "bridge_block_size": 8})
    untiled_loss, untiled_info = agent.replace(config=config).consistency_loss(batch, agent.network.params)
    np.testing.assert_allclose(loss, untiled_loss, atol=1e-7)
    np.testing.assert_allclose(info["valid_pairs"], untiled_info["valid_pairs"])
    updated, metrics = agent.update(batch)
    assert int(updated.network.step) == int(agent.network.step) + 1
    assert all(np.ndim(v) == 0 and np.isfinite(v) for v in metrics.values())
    assert any(not np.array_equal(a, b) for a, b in zip(
        jax.tree_util.tree_leaves(updated.network.params["modules_critic"]),
        jax.tree_util.tree_leaves(agent.network.params["modules_critic"])))


def test_unsupported_pairs_add_no_consistency_penalty():
    agent = tiny_agent()
    batch = dict(tiny_batch(), bridge_trajectory_ids=jnp.full(3, 99))
    loss, info = agent.consistency_loss(batch, agent.network.params)
    np.testing.assert_array_equal(loss, 0.)
    np.testing.assert_array_equal(info["valid_pairs"], 0.)


def test_one_sided_loss_counts_only_supported_value_violations():
    # Zero towers predict 0.5. Of five supported pairs, only the two adjacent
    # two-hop paths have target 0.9**2 above 0.5; the other targets are <=0.45.
    agent = tiny_agent(discount=0.9)
    zeros = jax.tree_util.tree_map(jnp.zeros_like, agent.network.params)
    agent = agent.replace(network=agent.network.replace(params=zeros))
    loss, info = agent.consistency_loss(tiny_batch(), zeros)
    np.testing.assert_allclose(loss, 0.03844, atol=1e-7)
    np.testing.assert_allclose(info["active_violation_fraction"], 0.4, atol=1e-7)


@pytest.mark.parametrize("overrides", [{"oracle_distill": True}, {"pe_type": "discrete"}])
def test_unsupported_modes_fail_before_training(overrides):
    module = matrix_module()
    config = module.get_config()
    config.update(overrides)
    with pytest.raises(ValueError):
        module.MatrixTRLAgent.create(3, tiny_batch(), config)


def test_flow_policy_returns_one_action_per_observation():
    module = matrix_module()
    config = module.get_config()
    config.update(dict(actor_hidden_dims=(8,), value_hidden_dims=(8,), latent_dim=4))
    config.frs.flow_steps = 2
    config.frs.num_samples = 3
    agent = module.MatrixTRLAgent.create(0, tiny_batch(), config)
    action = agent.sample_actions(tiny_batch()["observations"], tiny_batch()["actor_goals"],
                                  seed=jax.random.PRNGKey(9))
    assert action.shape == (3, 1)
    assert np.all(np.abs(action) <= 1)
