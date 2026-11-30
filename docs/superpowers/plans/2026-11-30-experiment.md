# OGBench Matrix TRL implementation plan

The user authorized implementation and publication of the proposed algorithm. Every run must use all eight H100 80 GB GPUs in one synchronous training job.

## Experiment

- Start with antmaze-large-navigate-v0 and cube-double-play-v0, full-state observations and goals. Four methods (TRL, CRL, dual-tower TRL, dual-tower TRL with one-sided transitive consistency), three seeds each.
- Preserve upstream losses and actors. Treat the matrix consistency algorithm as an unvalidated proposal. Compare compute-normalized learning curves as well as optimizer steps.
- Provide a paper-size quality profile and a larger network/batch throughput profile. Performance calibration on the actual server records GPU utilization, memory, synchronized updates/second, and eight-device array placement. Never claim hardware saturation without measurements.
- One host, eight devices, JAX named sharding. Support an eight-device data mesh and a four-data by two-model mesh. Each global step aggregates all shards and updates a single model.
- Evaluation runs asynchronously on CPU snapshots so environment stepping does not stall the GPU learner. Local logs and resumable checkpoints work without external logging services.

## Tasks and ownership

- [x] Model agent implements agents/matrix_trl.py, registers dual tower TRL, original loss plus tiled max-product single-sided penalty, grounded masks and numerical tests.
- [x] Runtime agent implements train.py and utils/distributed.py, checkpoint/resume, CPU evaluation worker, eight-device audit and synchronized timing.
- [x] Experiment agent implements scripts, configs, dependency pins, README and EXPERIMENT.md, dataset staging and result aggregation. Uses the runtime CLI agreed below.
- [x] Root implements utils/matrix_dataset.py with explicit observed trajectory support, installs a CPU verification environment, integrates and runs correctness tests, and creates the private GitHub repository. Remote commit verification is the release step after pushing.

## Shared interfaces

Runtime CLI uses argparse: --method {trl,crl,dual,transitive}, --env_name, --dataset_dir, --output_dir, --seed, --steps, --batch_size, --width, --depth, --latent_dim, --num_bridges, --bridge_block_size, --consistency_weight, --mesh_data, --mesh_model, --eval_interval, --eval_episodes, --checkpoint_interval, --log_interval, --resume, --benchmark_steps, --warmup_steps, --allow_cpu. Underscore spelling is canonical.

MatrixTRLAgent.get_config follows upstream TRL, adds latent_dim, num_bridges, bridge_block_size, consistency_weight. agent_name=matrix_trl. Both dual and transitive use this agent, consistency_weight=0 for dual. MatrixGCDataset extends GCDataset, injects batch index metadata: sample_indices, value_goal_indices, trajectory_ids. Extra replicated bridge arrays have keys bridge_observations, bridge_actions, bridge_goals, bridge_indices, bridge_trajectory_ids. Bridge candidates are actual logged state-action pairs. Initial support mask requires identical trajectory id and strict temporal ordering start < bridge < goal; endpoint identities and missing candidates contribute no consistency loss. Grounded cross-trajectory support is a later research extension.

All new tests address concrete failure modes: exact tiled reduction vs brute force, mask excludes unsupported bridges, gradient stops through targets, weight-zero ablation matches original loss with same network, single-device vs eight-virtual-CPU update, checkpoint restores RNG and optimizer, and experiment command generation.

## Verification limits

This development machine has no H100. Verify CPU execution and eight virtual devices locally. Server preflight and utilization audit are required before reporting real H100 throughput. Git publication is authorized, default repository visibility is private.
