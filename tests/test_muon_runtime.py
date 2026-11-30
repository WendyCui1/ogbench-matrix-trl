"""Muon is the experiment default and is reproducible across runtime boundaries."""
import numpy as np
import pytest


@pytest.mark.parametrize('method', ['trl', 'crl', 'dual', 'transitive'])
def test_all_experiment_methods_default_to_muon(method):
    from train import parser, build_config
    args = parser().parse_args(['--method', method, '--env_name', 'antmaze-large-navigate-v0',
                               '--dataset_dir', '/tmp/data', '--output_dir', '/tmp/run'])
    _, config = build_config(args)
    assert config.get('optimizer') == 'muon'
    assert config['muon_lr'] == 0.02
    assert config['aux_lr'] == 3e-4


def test_optimizer_options_propagate_and_reject_invalid_hyperparameters():
    from train import parser, build_config, validate_arguments
    base = ['--method', 'transitive', '--env_name', 'antmaze-large-navigate-v0',
            '--dataset_dir', '/tmp/data', '--output_dir', '/tmp/run']
    args = parser().parse_args(base + ['--muon_lr', '0.01', '--aux_lr', '0.0001',
                                     '--muon_momentum', '0.9', '--muon_ns_steps', '3',
                                     '--muon_ns_dtype', 'float32', '--weight_decay', '0.01'])
    validate_arguments(args)
    _, config = build_config(args)
    for name in ('muon_lr', 'aux_lr', 'muon_momentum', 'muon_ns_steps', 'muon_ns_dtype', 'weight_decay'):
        assert config[name] == getattr(args, name)
    for flag, value in [('muon_lr', 'nan'), ('aux_lr', '-1'), ('muon_momentum', '1'),
                        ('muon_ns_steps', '0'), ('weight_decay', '-1')]:
        bad = parser().parse_args(base + ['--' + flag, value])
        with pytest.raises(ValueError):
            validate_arguments(bad)


@pytest.mark.parametrize('method', ['trl', 'crl', 'dual', 'transitive'])
def test_real_network_optimizer_groups_are_audited(method):
    from train import parser, build_config, optimizer_audit
    args = parser().parse_args(['--method', method, '--env_name', 'antmaze-large-navigate-v0',
                               '--dataset_dir', '/tmp/data', '--output_dir', '/tmp/run',
                               '--width', '8', '--depth', '2', '--latent_dim', '8'])
    cls, config = build_config(args)
    example = {'observations': np.ones((4, 4), np.float32),
               'actor_goals': np.zeros((4, 4), np.float32),
               'value_goals': np.zeros((4, 4), np.float32),
               'actions': np.ones((4, 2), np.float32)}
    agent = cls.create(0, example, config)
    report = optimizer_audit(agent.network.params, agent.config)
    assert report['optimizer'] == 'muon'
    assert report['groups']['muon']['parameters'] > 0
    assert all('kernel' in row['path'] for row in report['groups']['muon']['tensors'])
    assert any('bias' in row['path'] and len(row['shape']) == 2
               for row in report['groups']['adamw']['tensors'])
    if method != 'crl':
        assert report['groups']['frozen']['parameters'] > 0


def test_real_muon_checkpoint_preserves_next_update(tmp_path):
    import jax
    from agents.matrix_trl import MatrixTRLAgent, get_config
    from train import save_checkpoint, load_checkpoint
    cfg = get_config()
    cfg.pe_type = 'rpg'
    cfg.actor_hidden_dims = (8, 8)
    cfg.value_hidden_dims = (8, 8)
    cfg.latent_dim = 8
    cfg.consistency_weight = 0.0
    cfg.muon_ns_dtype = 'float32'
    rng = np.random.default_rng(7)
    # The production sampler supplies the exact TRL triplet keys.
    from utils.datasets import Dataset
    from utils.matrix_dataset import MatrixGCDataset
    terminals = np.zeros(32, dtype=np.float32)
    terminals[-1] = 1
    raw = Dataset.create(observations=rng.normal(size=(32, 4)).astype(np.float32),
                         actions=rng.uniform(-1, 1, size=(32, 2)).astype(np.float32),
                         terminals=terminals, valids=1-terminals)
    batch = MatrixGCDataset(raw, cfg).sample(8)
    template = MatrixTRLAgent.create(1, batch, cfg)
    assert template.config['optimizer'] == 'muon'
    first, _ = template.update(batch)
    path = tmp_path / 'muon.pkl'
    save_checkpoint(path, first, 1, cfg.to_dict(), batch)
    restored, _ = load_checkpoint(path, template)
    expected, _ = first.update(batch)
    actual, _ = restored.update(batch)
    for want, got in zip(jax.tree_util.tree_leaves(expected), jax.tree_util.tree_leaves(actual)):
        np.testing.assert_array_equal(got, want)
