"""Muon for hidden Dense kernels, auxiliary AdamW, and frozen target networks.

The quintic iteration and uncorrected EMA/Nesterov rule follow the author's
implementation: https://github.com/KellerJordan/Muon/blob/master/muon.py.
This local implementation supports the experiment's pinned Optax 0.2.4.
"""

import math
import numbers
import re
from typing import NamedTuple

import jax
import jax.numpy as jnp
import optax


def optimizer_defaults():
    """Starting settings, not OGBench-tuned hyperparameters.

    The pre-existing ``lr`` config key is used only by explicit Adam runs.
    """
    return dict(optimizer="muon", muon_lr=0.02, muon_momentum=0.95,
                muon_ns_steps=5, muon_ns_dtype="bfloat16", weight_decay=0.0,
                aux_lr=3e-4)


def _optimizer_name(config):
    name = config.get("optimizer", "muon")
    if name not in ("muon", "adam"):
        raise ValueError(f"optimizer must be 'muon' or 'adam', got {name!r}")
    return name


def _validate_ns(ns_steps, ns_dtype):
    if isinstance(ns_steps, bool) or not isinstance(ns_steps, numbers.Integral) or ns_steps <= 0:
        raise ValueError("muon_ns_steps must be a positive integer")
    if ns_dtype not in ("bfloat16", "float32"):
        raise ValueError("muon_ns_dtype must be 'bfloat16' or 'float32'")


def _finite_number(config, key, lower, upper=None, inclusive_lower=False):
    value = config[key]
    if (isinstance(value, bool) or not isinstance(value, numbers.Real)
            or not math.isfinite(value)
            or (value < lower if inclusive_lower else value <= lower)
            or (upper is not None and value >= upper)):
        interval = f"{'[' if inclusive_lower else '('}{lower}, {upper or 'infinity'})"
        raise ValueError(f"{key} must be finite and in {interval}, got {value!r}")


def parameter_labels(params, config):
    """Label only known hidden Dense kernels; preserve the input PyTree type.

    Ensemble biases/norms may be rank two, so rank alone is insufficient.
    Critic and flow MLP final Dense layers are output projections. Unknown
    modules, encoders, and explicit actor heads conservatively use AdamW.
    Targets and the fixed oracle teacher never receive optimizer updates.
    """
    optimizer = _optimizer_name(config)
    path_leaves, tree = jax.tree_util.tree_flatten_with_path(params)
    paths = [tuple(getattr(key, "key", None) for key in path) for path, _ in path_leaves]
    containers = {
        ("modules_actor", "actor_net"): False,
        ("modules_actor", "mlp"): True,
        ("modules_critic", "value_net"): True,
        ("modules_critic", "phi"): True,
        ("modules_critic", "psi"): True,
    }
    final_layers = {}
    for path in paths:
        if len(path) == 4 and path[:2] in containers:
            match = re.fullmatch(r"Dense_(\d+)", str(path[2]))
            if match:
                index = int(match.group(1))
                final_layers[path[:2]] = max(final_layers.get(path[:2], -1), index)

    labels = []
    for path, (_, param) in zip(paths, path_leaves):
        root = path[0] if path else None
        if isinstance(root, str) and (root.startswith("modules_target_") or root == "modules_oracle_critic"):
            labels.append("frozen")
            continue
        label = "adam" if optimizer == "adam" else "adamw"
        if (optimizer == "muon" and len(path) == 4 and path[:2] in containers
                and path[-1] == "kernel" and getattr(param, "ndim", 0) in (2, 3)):
            match = re.fullmatch(r"Dense_(\d+)", str(path[2]))
            if match:
                index = int(match.group(1))
                is_output = containers[path[:2]] and index == final_layers[path[:2]]
                if not is_output:
                    label = "muon"
        labels.append(label)
    return jax.tree_util.tree_unflatten(tree, labels)


def orthogonalize_flax_kernel(gradient, ns_steps=5, ns_dtype="bfloat16"):
    """Approximate orthogonalization with the author's quintic polynomial.

    Flax stores kernels as [input, output], opposite to PyTorch. Each member
    of [ensemble, input, output] is an independent matrix. All operations
    act on full *logical* JAX arrays: under jit/NamedSharding, XLA supplies
    the cross-device reductions/matmul communication. Do not call this on
    local shards inside pmap or shard_map.

    Momentum and model parameters remain float32 in the training setup;
    only Newton--Schulz uses the selected compute dtype. The result is
    cast back to the input dtype after the orientation-aware shape factor.
    """
    _validate_ns(ns_steps, ns_dtype)
    if gradient.ndim not in (2, 3) or min(gradient.shape[-2:]) == 0:
        raise ValueError("Muon kernels must have shape [in, out] or [ensemble, in, out] with nonempty matrices")
    original_dtype = gradient.dtype
    dtype = jnp.bfloat16 if ns_dtype == "bfloat16" else jnp.float32

    def orthogonalize(matrix):
        # Convert Flax layout before calculating the PyTorch aspect ratio.
        x = matrix.T.astype(dtype)
        transpose = x.shape[0] > x.shape[1]
        if transpose:
            x = x.T
        x = x / (jnp.linalg.norm(x) + jnp.asarray(1e-7, dtype=dtype))
        for _ in range(ns_steps):
            gram = jnp.matmul(x, x.T, precision=jax.lax.Precision.HIGHEST)
            polynomial = -4.7750 * gram + 2.0315 * jnp.matmul(
                gram, gram, precision=jax.lax.Precision.HIGHEST)
            x = 3.4445 * x + jnp.matmul(polynomial, x, precision=jax.lax.Precision.HIGHEST)
        if transpose:
            x = x.T
        scale = math.sqrt(max(1.0, matrix.shape[1] / matrix.shape[0]))
        return (x.T.astype(jnp.float32) * scale).astype(original_dtype)

    return jax.vmap(orthogonalize)(gradient) if gradient.ndim == 3 else orthogonalize(gradient)


class MuonState(NamedTuple):
    momentum: optax.Updates


def _scale_by_muon(momentum, ns_steps, ns_dtype):
    def init_fn(params):
        return MuonState(jax.tree_util.tree_map(lambda p: jnp.zeros(p.shape, dtype=jnp.float32), params))

    def update_fn(updates, state, params=None):
        del params
        # The author's EMA convention, without bias correction; the Nesterov
        # blend uses the updated momentum. Accumulation stays in float32.
        new_momentum = jax.tree_util.tree_map(
            lambda g, m: momentum * m + (1.0 - momentum) * g.astype(jnp.float32),
            updates, state.momentum)

        def direction(g, m):
            nesterov = (1.0 - momentum) * g.astype(jnp.float32) + momentum * m
            return orthogonalize_flax_kernel(nesterov, ns_steps, ns_dtype).astype(g.dtype)

        directions = jax.tree_util.tree_map(direction, updates, new_momentum)
        return directions, MuonState(new_momentum)

    return optax.GradientTransformation(init_fn, update_fn)


def make_optimizer(params, config):
    """Build the grouped optimizer with immutable targets and oracle teacher."""
    settings = optimizer_defaults()
    settings.update(dict(config))
    name = _optimizer_name(settings)
    labels = parameter_labels(params, settings)
    if name == "adam":
        settings.setdefault("lr", 3e-4)
        _finite_number(settings, "lr", 0)
        return optax.multi_transform({"adam": optax.adam(settings["lr"]),
                                     "frozen": optax.set_to_zero()}, labels)

    for key in ("muon_lr", "aux_lr"):
        _finite_number(settings, key, 0)
    _finite_number(settings, "muon_momentum", 0, 1, inclusive_lower=True)
    _finite_number(settings, "weight_decay", 0, inclusive_lower=True)
    _validate_ns(settings["muon_ns_steps"], settings["muon_ns_dtype"])
    muon = optax.chain(
        _scale_by_muon(settings["muon_momentum"], settings["muon_ns_steps"], settings["muon_ns_dtype"]),
        optax.add_decayed_weights(settings["weight_decay"]),
        optax.scale(-settings["muon_lr"]),
    )
    auxiliary = optax.adamw(settings["aux_lr"], b1=0.9, b2=0.95, eps=1e-8,
                           weight_decay=settings["weight_decay"])
    return optax.multi_transform({"muon": muon, "adamw": auxiliary,
                                 "frozen": optax.set_to_zero()}, labels)
