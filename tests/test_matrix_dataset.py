import numpy as np
from ml_collections import ConfigDict

from utils.datasets import Dataset
from utils.matrix_dataset import MatrixGCDataset


def make_sampler(weight=1.0, length=8):
    size = 2 * length
    terminals = np.zeros(size)
    terminals[[length - 1, size - 1]] = 1
    data = Dataset.create(
        observations=np.arange(size * 3, dtype=np.float32).reshape(size, 3),
        actions=np.arange(size, dtype=np.float32).reshape(size, 1),
        terminals=terminals,
    )
    config = ConfigDict(dict(
        agent_name="matrix_trl", discount=0.99, num_bridges=16,
        consistency_weight=weight,
        dataset=dict(value_p_trajgoal=1.0, value_geom_sample=True),
    ))
    return MatrixGCDataset(data, config)


def test_bridge_actions_and_trajectories_are_logged():
    np.random.seed(5)
    sampler = make_sampler()
    batch = sampler.sample(32)
    indices = batch["bridge_indices"]
    np.testing.assert_equal(batch["bridge_actions"], sampler.dataset["actions"][indices])
    np.testing.assert_equal(batch["bridge_trajectory_ids"], indices // 8)
    np.testing.assert_equal(batch["trajectory_ids"], batch["sample_indices"] // 8)
    assert np.all(batch["value_goal_indices"] > batch["sample_indices"])
    assert np.all(batch["value_goal_indices"] // 8 == batch["trajectory_ids"])


def test_no_interior_segment_is_safe():
    sampler = make_sampler(length=2)
    batch = sampler.sample(8)
    valid = (
        (batch["sample_indices"][:, None] < batch["bridge_indices"][None, :])
        & (batch["bridge_indices"][None, :] < batch["value_goal_indices"][:, None])
        & (batch["trajectory_ids"][:, None] == batch["bridge_trajectory_ids"][None, :])
    )
    assert not valid.any()


def test_dual_ablation_does_not_sample_bridges():
    batch = make_sampler(weight=0.0).sample(8)
    assert "bridge_indices" not in batch
