"""The elements of an open PEPDO as a network of two layers.

The row layer ``A[s]`` and the column layer ``conj(A[t])`` meet in the Kraus leg of every site. The algorithm is
that of ``boundary``, with the contractions of ``kernels.two_layers``.
"""

from dataclasses import dataclass, replace
from functools import partial

import jax
import jax.numpy as jnp

from .boundary import log_amplitude, select
from .kernels import two_layers
from .network import Network


@partial(jax.tree_util.register_dataclass, data_fields=["tensors"], meta_fields=["chi"])
@dataclass(frozen=True)
class Density(Network):
    """An open PEPDO ready to be contracted.

    State ``s * d + t`` of a site has row state ``s`` and column state ``t``.

    Args:
        tensors: (L, L, d, K, D, D, D, D) with the Kraus leg before the bonds.
        chi: bond dimension of the boundary.
    """

    tensors: jax.Array
    chi: int

    kernel = two_layers
    layers = 2

    def log_element(self, rows, cols):
        """Complex logarithm of the element between the states ``rows`` and ``cols`` (L, L)."""
        layers = select(self.tensors, rows), select(self.tensors, cols).conj()
        return log_amplitude(layers, self.chi, self.kernel)

    def local_energy(self, qn, terms):
        """See ``energy.local_energy``."""
        if terms.coupled is None:
            # Only the row layer changes its state, so the states of a site start with its own.
            d = self.tensors.shape[2]
            states = (jnp.arange(d)[:, None] + jnp.arange(d)) % d
            terms = replace(terms, coupled=states)
        return super().local_energy(qn, terms)

    def replaced(self, states):
        """The row layer in all ``states``, the column layer in the current one."""
        y, x = jnp.indices(states.shape[:2])[..., None]
        return self.tensors[y, x, states], self.tensors[y, x, states[..., :1]].conj()

    def _row(self, y, states):
        x = jnp.arange(len(states))
        s, t = jnp.divmod(states, self.tensors.shape[2])
        return self.tensors[y, x, s], self.tensors[y, x, t].conj()

    def _variants(self, y):
        return self.tensors[y], self.tensors[y].conj()
