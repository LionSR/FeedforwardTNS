"""Density matrices of spinful electrons from purified PEPS on an open square lattice."""

from math import isqrt
from typing import Any

import jax
import jax.numpy as jnp
from flax import linen as nn
from jax.nn.initializers import normal
from netket.hilbert import SpinOrbitalFermions
from netket.utils.types import NNInitFunc

from netketx.peps.electron_density import log_density
from netketx.peps.electrons import used
from netketx.peps.fermions import electrons_per_spin, occupations, spin_order_sign


class FermionicPEPDO(nn.Module):
    r"""Logarithm of :math:`\rho(s, s')`, in the mode order of NetKet: down before up.

    The density matrix is :math:`\sum_N P_N \tilde\rho P_N`, with the projectors :math:`P_N` on the numbers
    of electrons of each spin. :math:`\tilde\rho` is the partial trace over one ancilla site per site of an
    even PEPS, see ``netketx.peps.electron_density``, and conserves only the parities of these numbers. The
    projection changes no mean of an operator that conserves the numbers. The tensors are in the format of
    ``netketx.peps.electrons.pack_sites`` with 16 states per site, for example of a thermal state from
    ``netketx.peps.simple_update``.

    On a Hilbert space with fixed numbers of electrons of each spin this is the block of these numbers. Use
    it with ``FermiHubbardJax`` of NetKet and ``netketx.sampler.renyi_samplers``. On the space with all
    numbers the Hamiltonian needs a chemical potential, and ``netketx.sampler.MetropolisFermionicPEPDO`` draws
    the samples.
    """

    hilbert: SpinOrbitalFermions
    bond_dim: int
    """Bond dimension of the purification, a multiple of 4."""
    chi: int
    """Bond dimension of the boundary, a multiple of 4. Without truncation it grows as ``bond_dim**2``."""
    kernel_init: NNInitFunc = normal(stddev=1.0)
    param_dtype: Any = jnp.float64
    contraction_dtype: Any = None

    def setup(self):
        if self.bond_dim % 4 or self.chi % 4:
            raise ValueError("The bond dimensions must be multiples of 4.")
        L, h = isqrt(self.hilbert.n_orbitals), self.bond_dim // 4
        shape = (L, L, 16, 4, 4, 4, h, h, h, h)
        self.tensors = self.param("tensors", self.kernel_init, shape, self.param_dtype)

    def contracted_tensors(self):
        tensors = self.tensors * used(len(self.tensors), self.bond_dim, 0, 4, 16)
        return tensors.astype(self.contraction_dtype or self.param_dtype)

    def __call__(self, x):
        tensors = self.contracted_tensors()
        s, t = map(occupations, jnp.split(x, 2, axis=-1))

        def one(s, t):
            same = jnp.all(electrons_per_spin(s) == electrons_per_spin(t))
            # An element that vanishes for every state must not reach the derivative.
            t = jnp.where(same, t, s)
            sign = spin_order_sign(s) * spin_order_sign(t)
            value = log_density(tensors, s, t, self.chi) + jnp.log(sign + 0j)
            return jnp.where(same, value, -jnp.inf)

        return jax.vmap(one)(s, t).reshape(x.shape[:-1])
