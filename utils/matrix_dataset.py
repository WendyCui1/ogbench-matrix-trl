"""Logged bridge sampling for the full-state, deterministic pilot experiment."""

import numpy as np

from utils.datasets import GCDataset


class MatrixGCDataset(GCDataset):
    """Sample ordinary TRL tuples and a shared bank of logged bridge actions.

    Bridge candidates come from the interiors of sampled trajectory segments.
    The critic checks strict temporal ordering separately for every start/goal
    combination. A missing supported bridge never becomes a negative label.
    """

    def __post_init__(self):
        super().__post_init__()
        if "oracle_reps" in self.dataset:
            raise ValueError("The pilot requires full-state goals, not oracle representations.")
        if self.config["dataset"]["value_p_trajgoal"] != 1.0:
            raise ValueError("Matrix TRL requires future goals from the same trajectory.")
        if int(self.config.get("num_bridges", 128)) < 1:
            raise ValueError("num_bridges must be positive.")

    def sample(self, batch_size, idxs=None, evaluation=False):
        batch = super().sample(batch_size, idxs=idxs, evaluation=evaluation)
        if float(self.config.get("consistency_weight", 0.0)) == 0.0:
            return batch
        starts = batch["sample_indices"]
        goals = batch["value_goal_indices"]
        eligible = np.flatnonzero(goals - starts > 1)
        if eligible.size == 0:
            # Endpoint candidates will be excluded by the strict support mask.
            eligible = np.arange(batch_size)
        rows = np.random.choice(eligible, size=int(self.config["num_bridges"]), replace=True)
        bridge_indices = ((starts[rows] + goals[rows]) // 2).astype(np.int32)
        observations = self.get_observations(bridge_indices)
        batch.update(
            bridge_observations=observations,
            bridge_actions=self.dataset["actions"][bridge_indices],
            bridge_goals=observations,
            bridge_indices=bridge_indices,
            bridge_trajectory_ids=np.searchsorted(
                self.terminal_locs, bridge_indices
            ).astype(np.int32),
        )
        return batch
