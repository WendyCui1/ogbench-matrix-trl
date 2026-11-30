"""Numerical and parameter-routing contracts for the experiment optimizer."""

import importlib
import importlib.util

import flax
import jax
import jax.numpy as jnp
import numpy as np
import optax
import pytest


def optimizers():
    assert importlib.util.find_spec("utils.optimizers"), "Muon optimizer implementation is missing"
    return importlib.import_module("utils.optimizers")


def actor_params(kernel):
    return {"modules_actor": {"actor_net": {"Dense_0": {"kernel": jnp.asarray(kernel)}}}}


def kernel_of(params):
    return params["modules_actor"]["actor_net"]["Dense_0"]["kernel"]


def spectral_reference(kernel, steps=5):
    """Independent float64 SVD evaluation of the author's scalar polynomial."""
    matrix = np.asarray(kernel, np.float64).T
    u, singular, vh = np.linalg.svd(matrix, full_matrices=False)
    singular /= np.linalg.norm(singular) + 1e-7
    for _ in range(steps):
        singular = 3.4445 * singular - 4.7750 * singular**3 + 2.0315 * singular**5
    return ((u * singular) @ vh).T * np.sqrt(max(1, matrix.shape[0] / matrix.shape[1]))


@pytest.mark.parametrize("shape", [(3, 7), (7, 3), (4, 4)])
def test_ns_matches_independent_spectral_reference_in_flax_orientation(shape):
    # Swapping the aspect-ratio factor, using a polar/SVD replacement, or
    # using a different polynomial/iteration count changes this expectation.
    module = optimizers()
    kernel = np.random.default_rng(1).normal(size=shape).astype(np.float32)
    actual = module.orthogonalize_flax_kernel(jnp.asarray(kernel), ns_steps=5, ns_dtype="float32")
    np.testing.assert_allclose(actual, spectral_reference(kernel), atol=3e-6, rtol=1e-5)


def test_ensemble_members_are_independent_even_with_different_gradient_scales():
    module = optimizers()
    kernels = np.random.default_rng(2).normal(size=(2, 3, 7)).astype(np.float32)
    kernels[0] *= 0.001
    actual = module.orthogonalize_flax_kernel(jnp.asarray(kernels), ns_dtype="float32")
    expected = np.stack([spectral_reference(kernel) for kernel in kernels])
    np.testing.assert_allclose(actual, expected, atol=3e-6, rtol=1e-5)
    changed = kernels.copy()
    changed[1] *= -100
    other = module.orthogonalize_flax_kernel(jnp.asarray(changed), ns_dtype="float32")
    np.testing.assert_array_equal(actual[0], other[0])


def test_default_bfloat16_ns_is_finite_and_restores_input_dtype():
    module = optimizers()
    matrix = jnp.array([[1., 0., 0., 0.], [0., 2., 0., 0.]], dtype=jnp.float32)
    actual = module.orthogonalize_flax_kernel(matrix)
    assert actual.dtype == matrix.dtype
    np.testing.assert_allclose(actual, spectral_reference(matrix), atol=0.06)
    zero = module.orthogonalize_flax_kernel(jnp.zeros((2, 3, 7), dtype=jnp.bfloat16))
    assert zero.dtype == jnp.bfloat16
    np.testing.assert_array_equal(zero, np.zeros((2, 3, 7)))


def test_parameter_groups_use_module_roles_not_tensor_rank_or_lexical_layer_order():
    module = optimizers()
    dense = {"kernel": jnp.ones((2, 3, 4)), "bias": jnp.ones((2, 4))}
    hidden_and_output = {"Dense_2": dense, "Dense_10": dense,
                         "LayerNorm_0": {"scale": jnp.ones((2, 4))}}
    params = flax.core.freeze({
        "modules_actor": {"actor_net": hidden_and_output, "mean_net": dense,
                          "log_std_net": dense, "logit_net": dense},
        "modules_critic": {"phi": hidden_and_output, "psi": hidden_and_output,
                           "value_net": hidden_and_output},
        "modules_target_critic": {"phi": hidden_and_output},
        "modules_oracle_critic": {"value_net": hidden_and_output},
        "modules_unrecognized": {"actor_net": hidden_and_output},
    })
    labels = module.parameter_labels(params, {})
    assert jax.tree_util.tree_structure(labels) == jax.tree_util.tree_structure(params)
    assert labels["modules_actor"]["actor_net"]["Dense_10"]["kernel"] == "muon"
    assert labels["modules_actor"]["actor_net"]["Dense_2"]["bias"] == "adamw"
    assert labels["modules_actor"]["actor_net"]["LayerNorm_0"]["scale"] == "adamw"
    for head in ("mean_net", "log_std_net", "logit_net"):
        assert labels["modules_actor"][head]["kernel"] == "adamw"
    for network in ("phi", "psi", "value_net"):
        assert labels["modules_critic"][network]["Dense_2"]["kernel"] == "muon"
        assert labels["modules_critic"][network]["Dense_10"]["kernel"] == "adamw"
    for network in ("modules_target_critic", "modules_oracle_critic"):
        assert set(jax.tree_util.tree_leaves(labels[network])) == {"frozen"}
    assert set(jax.tree_util.tree_leaves(labels["modules_unrecognized"])) == {"adamw"}
    flow_params = {"modules_actor": {"mlp": hidden_and_output}}
    flow_labels = module.parameter_labels(flow_params, {"pe_type": "frs"})
    assert flow_labels["modules_actor"]["mlp"]["Dense_2"]["kernel"] == "muon"
    assert flow_labels["modules_actor"]["mlp"]["Dense_10"]["kernel"] == "adamw"


def test_default_optimizer_uses_author_ema_nesterov_and_decoupled_decay_over_steps():
    module = optimizers()
    # Small gradients make epsilon sensitive to EMA-vs-trace and bias correction.
    params = actor_params(np.ones((2, 4), np.float32))
    config = dict(module.optimizer_defaults(), muon_ns_dtype="float32", weight_decay=0.2)
    tx = module.make_optimizer(params, config)
    state = tx.init(params)
    momentum = np.zeros((2, 4), np.float64)
    gradients = np.random.default_rng(5).normal(size=(3, 2, 4)).astype(np.float32) * 1e-6
    for gradient in gradients:
        momentum = 0.95 * momentum + 0.05 * gradient
        nesterov = 0.05 * gradient + 0.95 * momentum
        expected = -0.02 * (spectral_reference(nesterov) + 0.2 * np.asarray(kernel_of(params)))
        updates, state = jax.jit(tx.update)(actor_params(gradient), state, params)
        np.testing.assert_allclose(kernel_of(updates), expected, atol=1e-7, rtol=1e-5)
        params = optax.apply_updates(params, updates)
    assert all(leaf.dtype == jnp.float32 for leaf in jax.tree_util.tree_leaves(state)
               if jnp.issubdtype(leaf.dtype, jnp.floating))


def test_auxiliary_adamw_matches_reference_and_targets_ignore_gradients_and_decay():
    module = optimizers()
    params = {"modules_actor": {"mean_net": {"kernel": jnp.ones((2, 3))}},
              "modules_target_critic": {"kernel": jnp.ones((2, 3))},
              "modules_oracle_critic": {"kernel": jnp.ones((2, 3))}}
    config = dict(module.optimizer_defaults(), weight_decay=0.3)
    tx = module.make_optimizer(params, config)
    reference = optax.adamw(3e-4, b1=0.9, b2=0.95, eps=1e-8, weight_decay=0.3)
    state, ref_state = tx.init(params), reference.init(params)
    for step in range(3):
        grads = jax.tree_util.tree_map(lambda x: jnp.arange(x.size).reshape(x.shape) + step, params)
        updates, state = tx.update(grads, state, params)
        expected, ref_state = reference.update(grads, ref_state, params)
        np.testing.assert_allclose(updates["modules_actor"]["mean_net"]["kernel"],
                                   expected["modules_actor"]["mean_net"]["kernel"], rtol=1e-6)
        for frozen in ("modules_target_critic", "modules_oracle_critic"):
            np.testing.assert_array_equal(updates[frozen]["kernel"], np.zeros((2, 3)))
        params = optax.apply_updates(params, updates)


def test_explicit_adam_preserves_prior_updates_for_trainable_parameters():
    module = optimizers()
    params = actor_params(jnp.ones((2, 4)))
    assert set(jax.tree_util.tree_leaves(module.parameter_labels(params, {'optimizer': 'adam'}))) == {'adam'}
    tx = module.make_optimizer(params, dict(optimizer="adam", lr=0.004))
    reference = optax.adam(0.004)
    state, ref_state = tx.init(params), reference.init(params)
    for gradient in np.random.default_rng(9).normal(size=(3, 2, 4)).astype(np.float32):
        grads = actor_params(gradient)
        updates, state = tx.update(grads, state, params)
        expected, ref_state = reference.update(grads, ref_state, params)
        np.testing.assert_array_equal(kernel_of(updates), kernel_of(expected))


def test_checkpoint_roundtrip_preserves_next_update():
    module = optimizers()
    params = actor_params(jnp.ones((2, 4)))
    tx = module.make_optimizer(params, {})
    state = tx.init(params)
    grads = actor_params(jnp.arange(8, dtype=jnp.float32).reshape(2, 4))
    for _ in range(3):
        updates, state = tx.update(grads, state, params)
        params = optax.apply_updates(params, updates)
    restored_params, restored_state = flax.serialization.from_bytes(
        (params, state), flax.serialization.to_bytes((params, state)))
    expected = tx.update(grads, state, params)
    actual = tx.update(grads, restored_state, restored_params)
    for got, want in zip(jax.tree_util.tree_leaves(actual), jax.tree_util.tree_leaves(expected)):
        np.testing.assert_array_equal(got, want)


@pytest.mark.parametrize("field,value", [
    ("optimizer", "unknown"), ("muon_lr", 0), ("muon_lr", float("nan")),
    ("aux_lr", -1), ("muon_momentum", 1), ("muon_momentum", -0.1),
    ("muon_momentum", float("inf")), ("muon_ns_steps", 0),
    ("muon_ns_steps", 1.5), ("muon_ns_steps", True), ("muon_ns_dtype", "float16"),
    ("weight_decay", -1), ("weight_decay", float("nan")),
])
def test_invalid_configuration_is_rejected_before_compilation(field, value):
    module = optimizers()
    with pytest.raises(ValueError, match=field):
        module.make_optimizer(actor_params(jnp.ones((2, 4))), {field: value})
