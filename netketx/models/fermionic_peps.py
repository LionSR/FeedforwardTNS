"""Even PEPS of spinful electrons on an open square lattice."""

from math import isqrt
from typing import Any

import jax
import jax.numpy as jnp
from flax import linen as nn
from jax.nn.initializers import normal
from netket.hilbert import SpinOrbitalFermions
from netket.utils.types import NNInitFunc

from netketx.peps.electrons import Electrons, used
from netketx.peps.fermions import occupations, spin_order_sign, total_charge


class FermionicPEPS(nn.Module):
    """Logarithm of the amplitude of an even PEPS, in the mode order of NetKet: down before up.

    See ``netketx.peps.electrons``. Only the entries that parity allows are stored.
    """

    hilbert: SpinOrbitalFermions
    bond_dim: int
    group: int = 4
    """4 conserves the parity of each spin, 2 that of all electrons. It divides the bond dimension."""
    c: int = 2
    """The boundary bond dimension is ``c * bond_dim``."""
    kernel_init: NNInitFunc = normal(stddev=1.0)
    param_dtype: Any = jnp.float64
    contraction_dtype: Any = None

    @property
    def total(self):
        return total_charge(*self.hilbert.n_fermions_per_spin, self.group)

    def setup(self):
        L = isqrt(self.hilbert.n_orbitals)
        G = self.group
        h = self.bond_dim // G
        if self.bond_dim % G:
            raise ValueError(f"The bond dimension must be a multiple of {G}.")
        shape = (L, L, 4, G, G, G, h, h, h, h)
        self.tensors = self.param("tensors", self.kernel_init, shape, self.param_dtype)

    def site_tensors(self):
        """Packed site tensors (L, L, 4, G, G, G, D / G, ...), see ``netketx.peps.z2``."""
        return self.tensors * used(
            len(self.tensors), self.bond_dim, self.total, self.group
        )

    def labels(self, x):
        return occupations(x)

    def network(self, dtype=None, impl="auto"):
        """What the sampler, ``NetworkOperator`` and ``VMC_SR_PEPS`` contract, in the precision ``dtype``."""
        if impl not in ("auto", "einsum"):
            raise ValueError("A PEPS of electrons has only the einsum contractions.")
        dtype = dtype or self.contraction_dtype or self.param_dtype
        tensors = self.site_tensors().astype(dtype)
        return Electrons.build(tensors, self.c * self.bond_dim, self.total)

    def __call__(self, x):
        n = occupations(x)
        value = jax.vmap(self.network().log_amplitude)(n)
        sign = jax.vmap(spin_order_sign)(n)
        return (value + jnp.log(sign + 0j)).reshape(x.shape[:-1])
