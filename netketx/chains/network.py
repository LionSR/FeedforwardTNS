"""A product of chains as the one object that samplers, operators and drivers work with."""

from dataclasses import dataclass, replace
from functools import partial
from math import isqrt
from types import ModuleType

import jax
import jax.numpy as jnp
import numpy as np

from . import kernels
from .energy import local_energy


def as_paths(paths):
    """The sites of every chain as nested tuples, which can be a static argument."""
    return tuple(tuple(int(i) for i in path) for path in paths)


@partial(
    jax.tree_util.register_dataclass,
    data_fields=["tensors"],
    meta_fields=["paths", "closed", "kernel"],
)
@dataclass(frozen=True)
class Chains:
    r"""The amplitude :math:`\psi(\sigma) = \prod_c \mathrm{tr} \prod_p A^{c,p}[\sigma_{c(p)}]`.

    Args:
        tensors: (chains, length, d, D, D). An open chain is the element (0, 0) of its product: its first
            tensor holds the left vector in row 0 and its last one the right vector in column 0.
        paths: the site at every position of every chain. A chain shorter than the longest one ends in
            positions of site -1, whose tensors are the identity in every state.
        closed: take the trace instead of the element (0, 0).
        kernel: a module of ``kernels``.
    """

    tensors: jax.Array
    paths: tuple[tuple[int, ...], ...]
    closed: bool
    kernel: ModuleType

    @classmethod
    def build(cls, tensors, paths, closed=False, impl="auto"):
        """``impl`` is ``"auto"`` or a name in ``kernels.IMPLEMENTATIONS``."""
        paths = as_paths(paths)
        kernel = kernels.choose(impl, tensors.shape[-1], tensors.dtype, closed)
        return cls(tensors, paths, closed, kernel)

    def labels(self, states):
        """States (samples, sites) along the chains: (length, chains, samples)."""
        # The state at an empty position is irrelevant.
        return states[:, np.array(self.paths)].transpose(2, 1, 0)

    def ends(self, samples, D=None):
        """The empty product (chains, samples, rows, D), with one row for an open chain.

        ``D`` is by default the last axis of the tensors.
        """
        chains, D = self.tensors.shape[0], D or self.tensors.shape[-1]
        # Made from the tensors, so that ``jax.shard_map`` treats it as one value per device, like them.
        rows = D if self.closed else 1
        one = jnp.zeros_like(self.tensors, shape=(rows, D)) + jnp.eye(rows, D)
        one = one.astype(self.tensors.dtype)
        return jnp.broadcast_to(one, (chains, samples, *one.shape))

    def log_amplitude(self, states):
        """Complex logarithms of the amplitudes of the states (samples, sites)."""
        return self.kernel.log_amplitude(self, states)

    def local_energies(self, states, terms):
        """Local estimators of the ``pair_terms`` of an operator, (samples,)."""
        return local_energy(self, states, terms)

    def diagonal(self):
        r"""The chains of :math:`\rho(s, s)` with states ``s``, from those of ``double``."""
        d = isqrt(self.tensors.shape[2])
        return replace(self, tensors=self.tensors[:, :, :: d + 1])


def pack(left, middle, right):
    """Open chains (chains, d, D), (chains, m, d, D, D), (chains, d, D) as (chains, m + 2, d, D, D).

    More axes may follow the bonds.
    """
    shape = (len(middle), 1, *middle.shape[2:])
    first = jnp.zeros_like(middle, shape=shape).at[:, 0, :, 0].set(left)
    last = jnp.zeros_like(middle, shape=shape).at[:, 0, :, :, 0].set(right)
    return jnp.concatenate([first, middle, last], axis=1)


def double(tensors):
    """Transfer matrices of density-matrix chains (chains, length, d, D, D, K).

    With them a density matrix is a product of ordinary chains. A step costs ``D**4`` rather than the
    ``2 * D**3 * K`` of one layer after the other, which is no loss up to ``D = 2 * K``.

    Returns:
        (chains, length, d * d, D * D, D * D), where the state ``s * d + t`` stands for the row state
        ``s`` and the column state ``t``.
    """
    chains, length, d, D = tensors.shape[:4]
    pairs = jnp.einsum(
        "cpsabk,cptdek->cpstadbe", tensors, tensors.conj(), precision="highest"
    )
    return pairs.reshape(chains, length, d * d, D * D, D * D)
