"""Experimental dual-tower TRL with grounded all-pairs consistency.

The original TRL loss anchors values. The optional auxiliary loss raises online
values toward supported compositions, using a stopped target network and logged
bridge actions. It is an inequality regularizer, not an additional Bellman claim.
"""

import copy

import flax
import jax
import jax.numpy as jnp
from utils.optimizers import make_optimizer

from agents.trl import TRLAgent, get_config as trl_config
from utils.flax_utils import ModuleDict, TrainState
from utils.matrix_networks import DualTowerQ
from utils.networks import ActorVectorField, GCActor


def tiled_bridge_targets(
    start_phi,
    goal_psi,
    bridge_phi,
    bridge_psi,
    sample_indices,
    goal_indices,
    trajectory_ids,
    goal_trajectory_ids,
    bridge_indices,
    bridge_trajectory_ids,
    *,
    block_size,
    discount,
    ground_consecutive=True,
):
    """Max-product targets for B by G endpoints without a B by K by G tensor.

    Embeddings have shape (ensemble, count, latent_dim). Each leg takes the minimum
    across critics *before* multiplication. Two matrix products evaluate a
    bridge block, and a bounded B by bridge_block by goal_block tile is reduced.
    The caller bounds G through goal tiling; the full B by K by G is never built.
    Unsupported pairs return zero and a false support mask, never a negative label.
    """
    if block_size <= 0:
        raise ValueError("bridge block size must be positive")
    batch_size, goal_count = start_phi.shape[1], goal_psi.shape[1]
    bridge_count = bridge_phi.shape[1]
    initial = (jnp.zeros((batch_size, goal_count), dtype=start_phi.dtype),
               jnp.zeros((batch_size, goal_count), dtype=bool))
    if bridge_count == 0:
        return initial

    blocks = (bridge_count + block_size - 1) // block_size
    padding = blocks * block_size - bridge_count
    bridge_phi = jnp.pad(bridge_phi, ((0, 0), (0, padding), (0, 0)))
    bridge_psi = jnp.pad(bridge_psi, ((0, 0), (0, padding), (0, 0)))
    bridge_indices = jnp.pad(jnp.asarray(bridge_indices), (0, padding), constant_values=-1)
    bridge_trajectory_ids = jnp.pad(jnp.asarray(bridge_trajectory_ids), (0, padding), constant_values=-1)
    sample_indices, goal_indices = jnp.asarray(sample_indices), jnp.asarray(goal_indices)
    trajectory_ids, goal_trajectory_ids = jnp.asarray(trajectory_ids), jnp.asarray(goal_trajectory_ids)
    scale = jnp.sqrt(start_phi.shape[-1])

    def reduce_block(block, carry):
        offset = block * block_size
        phi = jax.lax.dynamic_slice_in_dim(bridge_phi, offset, block_size, axis=1)
        psi = jax.lax.dynamic_slice_in_dim(bridge_psi, offset, block_size, axis=1)
        indices = jax.lax.dynamic_slice_in_dim(bridge_indices, offset, block_size)
        trajectories = jax.lax.dynamic_slice_in_dim(bridge_trajectory_ids, offset, block_size)
        first = jnp.min(jax.nn.sigmoid(jnp.einsum("ebd,ekd->ebk", start_phi, psi) / scale), axis=0)
        second = jnp.min(jax.nn.sigmoid(jnp.einsum("ekd,egd->ekg", phi, goal_psi) / scale), axis=0)
        first_offset = indices[None, :] - sample_indices[:, None]
        second_offset = goal_indices[None, :] - indices[:, None]
        if ground_consecutive:
            first = jnp.where(first_offset == 1, discount, first)
            second = jnp.where(second_offset == 1, discount, second)
        first_support = ((trajectory_ids[:, None] == trajectories[None, :]) & (first_offset > 0))
        second_support = ((trajectories[:, None] == goal_trajectory_ids[None, :]) & (second_offset > 0))
        bridge_valid = offset + jnp.arange(block_size) < bridge_count

        valid = (first_support[:, :, None] & second_support[None, :, :]
                 & bridge_valid[None, :, None])
        candidates = first[:, :, None] * second[None, :, :]
        block_max = jnp.max(jnp.where(valid, candidates, 0), axis=1)
        target, supported = carry
        return jnp.maximum(target, block_max), supported | jnp.any(valid, axis=1)

    target, support = jax.lax.fori_loop(0, blocks, reduce_block, initial)
    return jax.lax.stop_gradient(target), support


class MatrixTRLAgent(TRLAgent):
    """TRL's actor, triplet loss, optimizer and EMA with dual-tower logits."""

    def consistency_loss(self, batch, grad_params):
        goal_count = min(self.config["matrix_goal_count"], batch["value_goals"].shape[0])
        goal_block = self.config["goal_block_size"]
        goals = batch["value_goals"][:goal_count]
        online_phi, online_psi = self.network.select("critic")(
            batch["observations"], goals, batch["actions"], encode_only=True, params=grad_params)
        target_phi, target_psi = self.network.select("target_critic")(
            batch["observations"], goals, batch["actions"], encode_only=True)
        bridge_phi, bridge_psi = self.network.select("target_critic")(
            batch["bridge_observations"], batch["bridge_goals"], batch["bridge_actions"], encode_only=True)
        blocks = (goal_count + goal_block - 1) // goal_block
        padding = blocks * goal_block - goal_count
        online_psi = jnp.pad(online_psi, ((0, 0), (0, padding), (0, 0)))
        target_psi = jnp.pad(target_psi, ((0, 0), (0, padding), (0, 0)))
        goal_indices = jnp.pad(batch["value_goal_indices"][:goal_count], (0, padding), constant_values=-1)
        # MatrixGCDataset guarantees each value goal is in its sample's trajectory.
        goal_trajectories = jnp.pad(batch["trajectory_ids"][:goal_count], (0, padding), constant_values=-1)
        scale = jnp.sqrt(self.config["latent_dim"])

        def reduce_goals(block, accumulated):
            offset = block * goal_block
            target_goals = jax.lax.dynamic_slice_in_dim(target_psi, offset, goal_block, axis=1)
            online_goals = jax.lax.dynamic_slice_in_dim(online_psi, offset, goal_block, axis=1)
            indices = jax.lax.dynamic_slice_in_dim(goal_indices, offset, goal_block)
            trajectories = jax.lax.dynamic_slice_in_dim(goal_trajectories, offset, goal_block)
            target, support = tiled_bridge_targets(
                target_phi, target_goals, bridge_phi, bridge_psi,
                batch["sample_indices"], indices, batch["trajectory_ids"], trajectories,
                batch["bridge_indices"], batch["bridge_trajectory_ids"],
                block_size=self.config["bridge_block_size"], discount=self.config["discount"],
                ground_consecutive=self.config["ground_consecutive"])
            support = support & ((offset + jnp.arange(goal_block)) < goal_count)[None, :]
            predictions = jax.nn.sigmoid(jnp.einsum("ebd,egd->ebg", online_phi, online_goals) / scale)
            penalty = jnp.mean(jnp.square(jax.nn.relu(target[None, ...] - predictions)), axis=0)
            active = support & jnp.any(target[None, ...] > predictions, axis=0)
            loss_sum, count, target_sum, active_count = accumulated
            return (loss_sum + jnp.sum(jnp.where(support, penalty, 0)),
                    count + jnp.sum(support),
                    target_sum + jnp.sum(jnp.where(support, target, 0)),
                    active_count + jnp.sum(active))

        zero = jnp.asarray(0., dtype=online_phi.dtype)
        loss_sum, count, target_sum, active_count = jax.lax.fori_loop(
            0, blocks, reduce_goals, (zero, zero, zero, zero))
        denominator = jnp.maximum(count, 1)
        loss = loss_sum / denominator
        return loss, dict(loss=loss, valid_pairs=count,
                          valid_fraction=count / (batch["observations"].shape[0] * goal_count),
                          active_violation_fraction=active_count / denominator,
                          target_mean=target_sum / denominator)

    def critic_loss(self, batch, grad_params):
        base_loss, info = super().critic_loss(batch, grad_params)
        # Upstream exposes the complete (ensemble,batch) loss, which is unsuitable
        # for per-step logging and host transfer in the distributed runner.
        info["q_loss"] = jnp.mean(info["q_loss"])
        info["base_loss"] = base_loss
        if self.config["consistency_weight"] == 0:
            # This ablation neither encodes the bank nor requires bridge metadata.
            return base_loss, info
        consistency, consistency_info = self.consistency_loss(batch, grad_params)
        loss = base_loss + self.config["consistency_weight"] * consistency
        info.update({f"consistency/{key}": value for key, value in consistency_info.items()})
        info["total_loss"] = loss
        return loss, info

    @jax.jit
    def sample_actions(self, observations, goals=None, seed=None, temperature=1.0):
        if self.config["pe_type"] != "frs":
            return super().sample_actions(observations, goals, seed, temperature)
        pe_info = self.config["frs"]
        shape = (pe_info["num_samples"], *observations.shape[:-1])
        repeated_obs = jnp.broadcast_to(observations, (*shape, observations.shape[-1]))
        repeated_goals = jnp.broadcast_to(goals, (*shape, goals.shape[-1]))
        actions = jax.random.normal(seed, (*shape, self.config["action_dim"]))
        for step in range(pe_info["flow_steps"]):
            times = jnp.full((*shape, 1), step / pe_info["flow_steps"])
            velocity = self.network.select("actor")(repeated_obs, repeated_goals, actions, times)
            actions = actions + velocity / pe_info["flow_steps"]
        actions = jnp.clip(actions, -1, 1)
        logits = self.network.select("critic")(repeated_obs, repeated_goals, actions)
        # Reduce the ensemble axis before choosing one of the sampled actions.
        best = jnp.argmax(jnp.min(logits, axis=0), axis=0)
        return jnp.take_along_axis(actions, best[None, ..., None], axis=0)[0]

    @classmethod
    def create(cls, seed, example_batch, config):
        config = config.to_dict() if hasattr(config, "to_dict") else copy.deepcopy(dict(config))
        if config["oracle_distill"]:
            raise ValueError("matrix TRL does not support oracle distillation")
        if config["pe_type"] not in ("frs", "rpg"):
            raise ValueError("matrix TRL currently supports continuous actions only")
        for key in ("latent_dim", "matrix_goal_count", "goal_block_size", "bridge_block_size"):
            if config[key] <= 0:
                raise ValueError(f"{key} must be positive")
        if config["consistency_weight"] < 0 or config["num_bridges"] < 0:
            raise ValueError("consistency_weight and num_bridges must be nonnegative")
        if not 0 < config["discount"] < 1:
            raise ValueError("discount must lie strictly between zero and one")
        observations, actions = example_batch["observations"], example_batch["actions"]
        goals = example_batch["actor_goals"]
        if observations.ndim != 2 or goals.shape[-1] != observations.shape[-1]:
            raise ValueError("matrix TRL requires vector full-state observations and goals")
        if example_batch["value_goals"].shape[-1] != observations.shape[-1]:
            raise ValueError("matrix TRL requires full-state value goals")
        action_dim = actions.shape[-1]
        critic = DualTowerQ(hidden_dims=tuple(config["value_hidden_dims"]),
                           latent_dim=config["latent_dim"], layer_norm=config["layer_norm"], num_ensembles=2)
        if config["pe_type"] == "frs":
            actor = ActorVectorField(hidden_dims=tuple(config["actor_hidden_dims"]),
                                     action_dim=action_dim, layer_norm=config["layer_norm"])
            actor_inputs = (observations, goals, actions, actions[..., :1])
        else:
            actor = GCActor(hidden_dims=tuple(config["actor_hidden_dims"]), action_dim=action_dim,
                            layer_norm=config["layer_norm"], state_dependent_std=False,
                            const_std=config["rpg"]["const_std"])
            actor_inputs = (observations, goals, actions)
        model = ModuleDict(dict(critic=critic, target_critic=copy.deepcopy(critic), actor=actor))
        rng, init_rng = jax.random.split(jax.random.PRNGKey(seed))
        params = model.init(init_rng, critic=(observations, goals, actions),
                            target_critic=(observations, goals, actions), actor=actor_inputs)["params"]
        params["modules_target_critic"] = params["modules_critic"]
        network = TrainState.create(model, params, tx=make_optimizer(params, config))
        config["action_dim"] = action_dim
        return cls(rng=rng, network=network, config=flax.core.freeze(config))


def get_config():
    config = trl_config()
    config.agent_name = "matrix_trl"
    config.latent_dim = 256
    config.num_bridges = 1024
    config.bridge_block_size = 64
    config.matrix_goal_count = 256
    config.goal_block_size = 32
    config.consistency_weight = 1.0
    config.ground_consecutive = True
    config.dataset.dataset_class = "MatrixGCDataset"
    return config
