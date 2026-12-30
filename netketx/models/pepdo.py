from abc import ABC, abstractmethod
from math import isqrt
from typing import Any

import jax
from flax import linen as nn
from jax import numpy as jnp
from jax.nn.initializers import normal
from netket.hilbert import HomogeneousHilbert
from netket.utils.types import NNInitFunc

from netketx.peps.boundary import select
from netketx.peps.density import density_network, log_density

from ._chain import finish, identity_offset
from ._peps import contract
from .peps import _site_tensors, _sites
from .utils import local_indices_mixed


def _double_layer(tensors, row, col):
    """Contract the Kraus leg of a row and a column tensor.

    Shapes: tensors [d, bonds..., K] -> [D^2, ...] with one pair of bonds per
    leg, the row layer first.
    """
    a, b = tensors[row], tensors[col].conj()
    legs = a.ndim - 1
    out = jnp.tensordot(a, b, axes=(-1, -1))
    # [a bonds, b bonds] -> pair up the bonds leg by leg.
    out = out.transpose([leg + layer * legs for leg in range(legs) for layer in (0, 1)])
    return out.reshape([n * n for n in a.shape[:-1]])


class AbstractPEPDOOpen(nn.Module, ABC):
    """A PEPDO on an open L x L lattice; subclasses choose how to contract it.

    The density matrix is the double-layer network of the site tensors with
    their conjugates, joined through the Kraus leg.
    """

    hilbert: HomogeneousHilbert
    bond_dim: int
    kraus_dim: int
    c: int = 2
    """The boundary bond dimension is ``c * bond_dim**2``."""
    kernel_init: NNInitFunc = normal(stddev=0.01)
    param_dtype: Any = jnp.float64
    log_mode: bool = False

    @property
    def boundary_dim(self):
        """Bond dimension of a truncated boundary."""
        return self.c * self.bond_dim**2

    def setup(self):
        d, D, Χ = self.hilbert.local_size, self.bond_dim, self.kraus_dim
        L = self._L = isqrt(self.hilbert.size)
        self._Dmax = self.boundary_dim

        def site_tensors(name, shape, n=D):
            # The legacy reference point: copies of the identity in C order,
            # which the trailing Kraus axis shifts off the bond axes.
            offset = identity_offset(shape, n, self.param_dtype)
            return self.param(name, self.kernel_init, shape, self.param_dtype) + offset

        corner = (d, D, D, Χ)
        self.left_up_corner = site_tensors("left_up_corner", corner)
        self.right_up_corner = site_tensors("right_up_corner", corner)
        self.left_dn_corner = site_tensors("left_dn_corner", corner)
        self.right_dn_corner = site_tensors("right_dn_corner", corner)

        border = (L - 2, d, D, D, D, Χ)
        self.up_border = site_tensors("up_border", border)
        self.dn_border = site_tensors("dn_border", border)
        self.left_border = site_tensors("left_border", border)
        self.right_border = site_tensors("right_border", border)

        self.grid = site_tensors("grid", (L - 2, L - 2, d, D, D, D, D, Χ), D * D)

    def __call__(self, x):
        s, t, batch_shape = local_indices_mixed(self.hilbert, x)
        shape = (-1, self._L, self._L)
        ρ = jax.vmap(self.contract_pepdo)(s.reshape(shape), t.reshape(shape))
        return finish(ρ, 0.0, self.log_mode).reshape(batch_shape)

    def sites(self):
        """The site tensors, grouped by their position on the lattice."""
        return _sites(self)

    @abstractmethod
    def contract_pepdo(self, qn_r, qn_c):
        """Density matrix element between ``qn_r`` and ``qn_c`` [L, L]."""


class PEPDOOpen(AbstractPEPDOOpen):
    """Boundary-MPS contraction with bonds truncated to ``c * bond_dim**2``."""

    svd_type: str = "eigh"  # default to 'eigh', can also be 'builtin'

    def contract_pepdo(self, qn_r, qn_c):
        qn = (qn_r, qn_c)
        return contract(_double_layer, self.sites(), qn, self._Dmax, self.svd_type)


class PEPDOOpenSketched(AbstractPEPDOOpen):
    """Boundary-MPS contraction with random sketches, differentiated through environments.

    It has the parameters of ``PEPDOOpen`` and truncates the boundary to the same bond dimension, but
    never forms a double-layer tensor. ``contraction_dtype`` is that of ``PEPSOpenSketched``.
    """

    contraction_dtype: Any = None

    def contracted_tensors(self):
        tensors = _site_tensors(self.sites())
        if self.contraction_dtype is None:
            return tensors
        return tensors.astype(self.contraction_dtype)

    def network(self):
        """The network whose environments give samples and energies, see ``density_network``."""
        return density_network(self.contracted_tensors(), self._Dmax)

    def log_element(self, qn_r, qn_c):
        """Complex logarithm of the density matrix element between ``qn_r`` and ``qn_c`` (L, L)."""
        tensors = self.contracted_tensors()
        return log_density(
            select(tensors, qn_r), select(tensors, qn_c).conj(), self._Dmax
        )

    def __call__(self, x):
        s, t, batch_shape = local_indices_mixed(self.hilbert, x)
        shape = (-1, self._L, self._L)
        logρ = jax.vmap(self.log_element)(s.reshape(shape), t.reshape(shape))
        if self.log_mode:
            return logρ.reshape(batch_shape)
        ρ = jnp.exp(logρ)
        ρ = ρ if jnp.iscomplexobj(self.contracted_tensors()) else ρ.real
        return ρ.reshape(batch_shape)

    def contract_pepdo(self, qn_r, qn_c):
        return jnp.exp(self.log_element(qn_r, qn_c))


class PEPDOOpenExact(AbstractPEPDOOpen):
    """Exact contraction: the boundary bonds grow with every row."""

    def contract_pepdo(self, qn_r, qn_c):
        return contract(_double_layer, self.sites(), (qn_r, qn_c))
