"""Physical-only encoders and string contractions for NetKet's log interface."""

from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
from flax import linen as nn
from netket.hilbert import HomogeneousHilbert

from ._chain import finish, sweep


def _feature_activation(z):
    """Split tanh is bounded and non-holomorphic for complex parameters."""
    if jnp.iscomplexobj(z):
        return jnp.tanh(z.real) + 1j * jnp.tanh(z.imag)
    return jnp.tanh(z)


class DenseFeatures(nn.Module):
    """Global MLP, one feature vector per physical site."""

    width: int = 16
    features: int = 4
    param_dtype: Any = jnp.float64

    @nn.compact
    def __call__(self, x):
        x = x.astype(self.param_dtype)
        y = _feature_activation(nn.Dense(self.width, param_dtype=x.dtype)(x))
        return nn.Dense(x.shape[-1] * self.features, param_dtype=x.dtype)(y).reshape(
            *x.shape, self.features
        )


class GraphFeatures(nn.Module):
    """Shared local message passing on the undirected edges of any lattice."""

    edges: tuple[tuple[int, int], ...]
    features: int = 4
    depth: int = 2
    param_dtype: Any = jnp.float64

    @nn.compact
    def __call__(self, x):
        if not self.edges or self.depth < 1:
            raise ValueError("GraphFeatures needs edges and positive depth.")
        edges = jnp.asarray(self.edges)
        src, dst = jnp.concatenate((edges, edges[:, ::-1])).T
        h = x[..., None].astype(self.param_dtype)
        degree = jnp.bincount(dst, length=x.shape[-1]).clip(min=1)
        for _ in range(self.depth):
            neighbors = jnp.zeros_like(h).at[:, dst].add(h[:, src]) / degree[:, None]
            h = _feature_activation(
                nn.Dense(self.features, param_dtype=h.dtype)(
                    jnp.concatenate((h, neighbors), axis=-1)
                )
            )
        return h


def site_reference(kraus_dim: int | None, bond_dim: int, initial_overlap: float, dtype):
    """Reference point [2, kraus, D, D] the stored BackflowSBS tensors are relative to.

    A noisy product reference. With kraus_dim >= 2 the zero-noise limit is
    K proportional to I if the paths cover all sites; initial_overlap moves it
    off the exact nodes.
    """
    k = 1 if kraus_dim is None else kraus_dim
    reference = jnp.eye(2, k) if k > 1 else jnp.ones((2, 1))
    if initial_overlap:
        if k < 2 or not 0 <= initial_overlap < 1:
            raise ValueError(
                "An initial overlap in [0,1) needs at least two Kraus states."
            )
        # Unit-norm ancillary rows with inner product r. For a site on m
        # strings the noise-free one-flip ratio is r**m, not r.
        angle = 0.5 * np.arcsin(initial_overlap)
        reference = reference.at[:, :2].set(
            jnp.array([[np.cos(angle), np.sin(angle)], [np.sin(angle), np.cos(angle)]])
        )
    return (reference[..., None, None] * jnp.eye(bond_dim)).astype(dtype)


def _contract(tensors, *, mixed, closed):
    """log of one path from its site matrices, [length, copies, kraus, D, D]."""
    D = tensors.shape[-1]
    eye = jnp.eye(D * D if mixed else D, dtype=tensors.dtype)
    env = eye if closed else eye[0]
    if mixed:
        env = env.reshape(*env.shape[:-1], D, D)

    def step(env, a):
        if not mixed:
            return env @ a[0, 0]
        # Contract one layer at a time; no D² x D² transfer matrix for open strings.
        half = jnp.einsum("...ij,cik->...cjk", env, a[0])
        return jnp.einsum("...cjk,cjl->...kl", half, a[1].conj())

    # Start with a data-dependent carry: under NetKet's sharded lazy NTK
    # the constant boundary and the sample-dependent tensors vary on different axes.
    env, lognorm = sweep(step, step(env, tensors[0]), tensors[1:], log=True)
    value = jnp.trace(env.reshape(len(env), -1)) if closed else env.ravel()[0]
    return finish(value.astype(jnp.complex128), lognorm, log=True)


class BackflowSBS(nn.Module):
    """SBS for MCState (kraus_dim=None) or log ρ̃ for MCMixedState (kraus_dim>=1).

    The encoder maps [batch, sites] to [batch, sites, features]. It is run once
    per physical configuration, never on a concatenated pair. Strings of the same
    length are batched. Each visit has its own tensor and ancillary index; the
    small feature-to-tensor projection is shared across visits. Set encoder=None
    for a matched bare SBS. closed refers to virtual trace, not lattice PBC.
    """

    hilbert: HomogeneousHilbert
    paths: tuple[tuple[int, ...], ...]
    bond_dim: int
    encoder: nn.Module | None = None
    kraus_dim: int | None = None
    closed: bool = False
    param_dtype: Any = jnp.float64
    initial_overlap: float = 0.0

    @nn.compact
    @jax.default_matmul_precision("highest")  # as in _chain.contract
    def __call__(self, x):
        n, d = self.hilbert.size, self.bond_dim
        mixed = self.kraus_dim is not None
        copies, k = (2, self.kraus_dim) if mixed else (1, 1)
        if self.hilbert.local_size != 2 or x.shape[-1] != copies * n or min(d, k) < 1:
            raise ValueError(
                "Expected binary sites, positive dimensions and one configuration per copy."
            )
        if not self.paths or any(
            not p or min(p) < 0 or max(p) >= n for p in self.paths
        ):
            raise ValueError("Specify nonempty paths on the physical lattice.")
        flat = x.reshape(-1, n)
        indices = self.hilbert.states_to_local_indices(flat)
        features = self.encoder(flat) if self.encoder is not None else None
        init = nn.initializers.normal(stddev=0.05 / np.sqrt(d))
        if features is not None:
            if features.ndim != 3 or features.shape[:2] != flat.shape:
                raise ValueError("The encoder must return [batch, sites, features].")
            projection = self.param(
                "projection", init, (2, features.shape[-1], k, d, d), self.param_dtype
            )
            # Compute the backflow once per site, not once per string visit.
            correction = jnp.einsum("bnf,bnfcij->bncij", features, projection[indices])
        reference = site_reference(
            self.kraus_dim, d, self.initial_overlap, self.param_dtype
        )
        total = 0.0
        groups = {}
        for path in self.paths:
            groups.setdefault(len(path), []).append(path)
        for length, group in groups.items():
            sites = jnp.asarray(group)
            base = self.param(
                f"tensors_{length}",
                init,
                (len(group), length, 2, k, d, d),
                self.param_dtype,
            )
            labels = indices[:, sites]
            a = (base + reference)[
                jnp.arange(len(group))[:, None], jnp.arange(length), labels
            ]
            if features is not None:
                a = a + correction[:, sites]
            a = a.reshape(-1, copies, len(group), length, k, d, d)
            a = jnp.moveaxis(a, 1, 3)  # [batch, strings, length, copies, kraus, D, D]
            per_string = jax.vmap(
                jax.vmap(lambda t: _contract(t, mixed=mixed, closed=self.closed))
            )
            total = total + per_string(a).sum(axis=1)
        return total.reshape(x.shape[:-1])
