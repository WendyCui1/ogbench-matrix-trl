"""One synchronous learner over a named data/model mesh (no per-GPU runs)."""
from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
from jax.sharding import Mesh, NamedSharding, PartitionSpec as P


def create_mesh(data: int, model: int, *, allow_cpu=False):
    """Require the experiment's eight local devices; CPU is verification only."""
    if (data, model) not in ((8, 1), (4, 2)):
        raise ValueError("Use --mesh_data 8 --mesh_model 1 or --mesh_data 4 --mesh_model 2")
    devices = jax.devices()
    if jax.process_count() != 1 or len(devices) != 8 or len(jax.local_devices()) != 8:
        raise ValueError(f"This single-host experiment requires exactly 8 visible devices; found {len(devices)}. "
                         "CPU tests: XLA_FLAGS=--xla_force_host_platform_device_count=8")
    if not allow_cpu and any(d.platform != "gpu" for d in devices):
        raise ValueError("Training requires 8 GPUs; --allow_cpu is only for smoke verification")
    return Mesh(np.asarray(devices, dtype=object).reshape(data, model), ("data", "model"))


def state_sharding(value, mesh):
    """Shard floating parameter/optimizer matrices, replicate vectors, counters and RNG."""
    shape = np.shape(value)
    dtype = getattr(value, "dtype", np.asarray(value).dtype if not hasattr(value, "dtype") else None)
    spec = [None] * len(shape)
    size = mesh.shape["model"]
    if size > 1 and len(shape) >= 2 and jnp.issubdtype(dtype, jnp.floating):
        # For ensemble kernels, never shard the ensemble axis itself.
        axes = range(len(shape) - 1, (0 if len(shape) > 2 else -1), -1)
        for axis in axes:
            if shape[axis] >= size and shape[axis] % size == 0:
                spec[axis] = "model"
                break
    return NamedSharding(mesh, P(*spec))


def place_state(state, mesh):
    return jax.tree_util.tree_map(lambda x: jax.device_put(x, state_sharding(x, mesh)), state)


def place_batch(batch, mesh):
    """Keep the same bridge pool on every data shard; split ordinary rows globally."""
    result = {}
    for key, value in batch.items():
        value = np.asarray(value)
        if key.startswith("bridge_") or value.ndim == 0:
            spec = P()
        else:
            if value.shape[0] % mesh.shape["data"]:
                raise ValueError(f"{key}: leading size {value.shape[0]} is not divisible by data mesh")
            spec = P("data", *([None] * (value.ndim - 1)))
        result[key] = jax.device_put(value, NamedSharding(mesh, spec))
    return result


def compile_update(update_fn, state, batch, mesh):
    """Global-array JIT: autodiff sees the global batch, including CRL negatives.

    Explicit output layouts retain model/optimizer partitions after every update.
    The compiler inserts collectives; there are no independent per-replica losses.
    """
    s_layout = jax.tree_util.tree_map(lambda x: x.sharding, state)
    b_layout = jax.tree_util.tree_map(lambda x: x.sharding, batch)
    return jax.jit(update_fn, in_shardings=(s_layout, b_layout),
                   out_shardings=(s_layout, NamedSharding(mesh, P())), donate_argnums=(0,))


def placement_audit(state, batch, mesh):
    """Inspect actual returned arrays, not just the requested mesh configuration."""
    records = []
    expected = {str(d) for d in mesh.devices.flat}
    model_count = data_count = 0
    for group, tree in (("state", state), ("batch", batch)):
        for path, value in jax.tree_util.tree_flatten_with_path(tree)[0]:
            if not isinstance(value, jax.Array):
                raise ValueError(f"Unplaced {group} leaf: {path}")
            actual = {str(s.device) for s in value.addressable_shards}
            if actual != expected:
                raise ValueError(f"{group} {path} is not present on all eight devices: {actual}")
            spec = getattr(value.sharding, "spec", P())
            model_count += int(group == "state" and "model" in spec)
            data_count += int(group == "batch" and "data" in spec)
            records.append({"group": group, "path": jax.tree_util.keystr(path), "shape": list(value.shape),
                            "dtype": str(value.dtype), "partition_spec": str(spec),
                            "fully_replicated": value.sharding.is_fully_replicated,
                            "shards": [{"device": str(s.device), "shape": list(s.data.shape),
                                        "index": str(s.index)} for s in value.addressable_shards]})
    if not data_count:
        raise ValueError("No batch arrays are data sharded")
    if mesh.shape["model"] > 1 and not model_count:
        raise ValueError("No model/optimizer matrices are model sharded")
    return {"device_count": len(expected), "devices": [str(d) for d in mesh.devices.flat],
            "device_kinds": [d.device_kind for d in mesh.devices.flat], "mesh": dict(mesh.shape),
            "model_sharded_leaf_count": model_count, "data_sharded_leaf_count": data_count,
            "leaves": records}
