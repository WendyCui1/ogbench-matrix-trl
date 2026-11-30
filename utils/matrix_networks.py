"""Dual-tower logits with an embedding-only path for blocked matrix backups."""

import jax.numpy as jnp

from utils.networks import GCBilinearValue


class DualTowerQ(GCBilinearValue):
    """Return logits; callers apply sigmoid to obtain TRL discounted reachability.

    The two towers are shared between ordinary TRL and matrix consistency losses.
    Unlike a contrastive classifier, these logits are trained using TRL targets.
    ``encode_only`` allows different numbers of state-action and goal inputs.
    """

    def __call__(self, observations, goals, actions=None, encode_only=False):
        inputs = observations if actions is None else jnp.concatenate([observations, actions], axis=-1)
        phi = self.phi(inputs)
        psi = self.psi(goals)
        if encode_only:
            return phi, psi
        return jnp.sum(phi * psi, axis=-1) / jnp.sqrt(self.latent_dim)
