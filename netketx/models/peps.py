from abc import ABC, abstractmethod
from math import isqrt
from typing import Any

import jax
from flax import linen as nn
from jax import numpy as jnp
from jax.nn.initializers import normal
from netket.hilbert import HomogeneousHilbert
from netket.hilbert.constraint import SumConstraint
from netket.utils.types import NNInitFunc

from netketx.peps import Ket
from netketx.peps.boundary import rotate

from . import peps_env as env
from ._chain import finish, identity_offset
from ._peps import Sites, contract
from .utils import local_indices


class AbstractPEPSOpen(nn.Module, ABC):
    """A PEPS on an open L x L lattice; subclasses choose how to contract it.

    Every site tensor is stored relative to the identity between its
    horizontal (corners, left and right borders: vertical) pair of bonds.
    """

    hilbert: HomogeneousHilbert
    bond_dim: int
    c: int = 2
    """The boundary bond dimension is ``c * bond_dim``."""
    kernel_init: NNInitFunc = normal(stddev=0.01)
    param_dtype: Any = jnp.float64
    log_mode: bool = False

    def setup(self):
        d, D = self.hilbert.local_size, self.bond_dim
        L = self._L = isqrt(self.hilbert.size)
        self._Dmax = self.boundary_dim

        def site_tensors(name, shape, n=D):
            offset = identity_offset(shape, n, self.param_dtype)
            return self.param(name, self.kernel_init, shape, self.param_dtype) + offset

        corner = (d, D, D)
        self.left_up_corner = site_tensors("left_up_corner", corner)
        self.right_up_corner = site_tensors("right_up_corner", corner)
        self.left_dn_corner = site_tensors("left_dn_corner", corner)
        self.right_dn_corner = site_tensors("right_dn_corner", corner)

        border = (L - 2, d, D, D, D)
        self.up_border = site_tensors("up_border", border)
        self.dn_border = site_tensors("dn_border", border)
        self.left_border = site_tensors("left_border", border)
        self.right_border = site_tensors("right_border", border)

        self.grid = site_tensors("grid", (L - 2, L - 2, d, D, D, D, D), D * D)

    @property
    def boundary_dim(self):
        """Bond dimension of a truncated boundary."""
        return self.c * self.bond_dim

    def site_tensors(self):
        """All tensors as one zero-padded array (L, L, d, D, D, D, D); see ``_site_tensors``."""
        return _site_tensors(self.sites())

    def labels(self, x):
        """The state of every site (n_samples, L, L) of configurations (n_samples, L * L)."""
        L = isqrt(self.hilbert.size)
        return local_indices(self.hilbert, x)[0].reshape(-1, L, L)

    def network(self, dtype=None, impl="auto"):
        """What ``MetropolisPEPS``, ``NetworkOperator`` and ``VMC_SR_PEPS`` contract, in the precision ``dtype``.

        ``impl`` is an implementation in ``netketx.peps.kernels``.
        """
        tensors = self.site_tensors().astype(dtype or self.param_dtype)
        return Ket.build(tensors, self.boundary_dim, impl)

    def __call__(self, x):
        labels, batch_shape = local_indices(self.hilbert, x)
        ψ = jax.vmap(self.contract_peps)(labels.reshape(-1, self._L, self._L))
        return finish(ψ, 0.0, self.log_mode).reshape(batch_shape)

    def local_estimators(self, x, terms):
        r"""Local estimators :math:`\sum_{\sigma'} \langle\sigma|O|\sigma'\rangle \psi(\sigma')/\psi(\sigma)`.

        The boundary environments of each configuration are contracted once and
        shared by all terms, so no connected configuration is contracted again.
        They are truncated to ``boundary_dim`` with their own scheme, and agree
        with ``__call__`` up to the truncation error of both.

        Args:
            x: configurations [..., n].
            terms: the operator as matrices per patch, from ``peps_env.patch_terms``.
        """
        labels, batch_shape = local_indices(self.hilbert, x)
        tensors, chi = self.site_tensors(), self.boundary_dim
        estimators = jax.vmap(lambda qn: env.local_energy(tensors, qn, chi, terms))
        return estimators(labels.reshape(-1, self._L, self._L)).reshape(batch_shape)

    def sweep(self, key, x):
        r"""Configurations after one pass of heat-bath updates over the lattice.

        Every site is drawn in turn from :math:`|\psi|^2` given the others. If the
        Hilbert space fixes the sum of the local states, every pair of neighbours
        is drawn instead, among the configurations with the sum it has; the local
        states of a homogeneous space are evenly spaced, so indices are summed. The
        environments are reused along the pass and truncated to ``boundary_dim``.

        Args:
            key: a PRNG key.
            x: configurations [..., n].
        """
        constraint = self.hilbert.constraint
        if not isinstance(constraint, SumConstraint | None):
            raise NotImplementedError(f"No sweep preserves {constraint}.")
        patches = ((1, 1),) if constraint is None else ((1, 2), (2, 1))
        labels, _ = local_indices(self.hilbert, x)
        tensors, chi = self.site_tensors(), self.boundary_dim
        swept = jax.vmap(
            lambda key, qn: env.sweep(
                key, tensors, qn, chi, patches, conserve=constraint is not None
            )
        )(jax.random.split(key, len(labels)), labels.reshape(-1, self._L, self._L))
        states = self.hilbert.local_indices_to_states(swept.reshape(labels.shape))
        return states.reshape(jnp.shape(x)).astype(jnp.result_type(x))

    def sites(self):
        """The site tensors, grouped by their position on the lattice."""
        return _sites(self)

    @abstractmethod
    def contract_peps(self, qn):
        """Amplitude of the configuration ``qn`` [L, L]."""


class PEPSOpen(AbstractPEPSOpen):
    """Boundary-MPS contraction with bonds truncated to ``c * bond_dim``."""

    svd_type: str = "eigh"  # default to 'eigh', can also be 'builtin'

    def contract_peps(self, qn):
        return contract(_pick, self.sites(), (qn,), self._Dmax, self.svd_type)


class PEPSOpenSketched(AbstractPEPSOpen):
    """Boundary-MPS contraction with random sketches, differentiated through environments.

    It has the parameters of ``PEPSOpen`` and truncates the boundary to the same bond dimension.
    """

    contraction_dtype: Any = None
    """Precision of the contraction alone, for example ``jnp.float16``. ``MetropolisPEPS``, ``NetworkOperator``
    and ``VMC_SR_PEPS`` follow it; the last two can be set apart."""
    impl: str = "auto"
    """Implementation of the contractions, ``"einsum"`` or ``"triton"``; see ``netketx.peps.kernels``."""

    def network(self, dtype=None, impl="auto"):
        return super().network(
            dtype or self.contraction_dtype, self.impl if impl == "auto" else impl
        )

    def __call__(self, x):
        labels, batch_shape = local_indices(self.hilbert, x)
        network = self.network()
        logψ = jax.vmap(network.log_amplitude)(labels.reshape(-1, self._L, self._L))
        if self.log_mode:
            return logψ.reshape(batch_shape)
        ψ = jnp.exp(logψ)
        ψ = ψ if jnp.iscomplexobj(network.tensors) else ψ.real
        return ψ.reshape(batch_shape)

    def contract_peps(self, qn):
        return jnp.exp(self.network().log_amplitude(qn))


class PEPSOpenRotated(PEPSOpenSketched):
    r"""``PEPSOpenSketched`` with one tensor for the four sites that a rotation by 90 degrees relates.

    The amplitude satisfies :math:`\psi(R\sigma) = \psi(\sigma)`. The parameters are the tensors of the
    upper left quadrant, a quarter of those of ``PEPSOpen``, and the cost of an amplitude is the same.
    The Hamiltonian has to be invariant, and its ground state too: with a Marshall sign rule this holds
    for zero magnetization on a lattice of even length, the only lengths supported.
    """

    def setup(self):
        d, D = self.hilbert.local_size, self.bond_dim
        L = self._L = isqrt(self.hilbert.size)
        if L % 2:
            raise ValueError("The center of a lattice of odd length has no quadrant.")
        self._Dmax = self.boundary_dim
        shape = (L // 2, L // 2, d, D, D, D, D)
        self.quadrant = self.param("quadrant", self._start, shape, self.param_dtype)

    def _start(self, key, shape, dtype):
        """A product state on bond index 0 plus noise. The unused entries of a missing bond are 0."""
        tensors = self.kernel_init(key, shape, dtype).at[..., 0, 0, 0, 0].add(1)
        tensors = tensors.at[0, :, :, 1:].set(0)
        return tensors.at[:, 0, :, :, 1:].set(0)

    def site_tensors(self):
        half, _, d, D, *_ = self.quadrant.shape
        used = self.quadrant.at[0, :, :, 1:].set(0).at[:, 0, :, :, 1:].set(0)
        tensors = jnp.zeros((2 * half, 2 * half, d, D, D, D, D), used.dtype)
        tensors = quarter = tensors.at[:half, :half].set(used)
        for _ in range(3):
            quarter = rotate(quarter)
            tensors = tensors + quarter
        return tensors

    def sites(self):
        raise NotImplementedError("Use site_tensors().")


class PEPSOpenExact(AbstractPEPSOpen):
    """Exact contraction: the boundary bonds grow with every row."""

    @property
    def boundary_dim(self):
        # A truncation projects the block of the sites up to a bond. Its rank is
        # bounded by their legs, of which a bond before the last has at most L - 2,
        # and at the last bond by the one leg of the last site.
        return self.bond_dim ** max(isqrt(self.hilbert.size) - 2, 1)

    def contract_peps(self, qn):
        return contract(_pick, self.sites(), (qn,))


def _pick(tensor, index):
    return tensor[index]


def _sites(module):
    return Sites(
        module.left_up_corner,
        module.right_up_corner,
        module.left_dn_corner,
        module.right_dn_corner,
        module.up_border,
        module.dn_border,
        module.left_border,
        module.right_border,
        module.grid,
    )


def _site_tensors(sites):
    """All tensors as one zero-padded array (L, L, d, D, D, D, D), with any axes behind the bonds.

    The legs after the physical one are (up, left, right, down). A leg that an open boundary lacks is
    padded to D and carries the tensor at index 0. The parameters of the lower half are stored with
    their first leg pointing down, so they are transposed here. The middle row of an odd L belongs to the
    upper half.
    """
    rows, _, d, D, *_ = sites.grid.shape
    L, half, extra = rows + 2, (rows + 1) // 2, sites.grid.shape[7:]
    T = jnp.zeros_like(sites.grid, shape=(L, L, d, D, D, D, D, *extra))

    T = T.at[0, 0, :, 0, 0].set(sites.left_up)
    T = T.at[0, L - 1, :, 0, :, 0].set(sites.right_up)
    T = T.at[0, 1:-1, :, 0].set(sites.up)
    T = T.at[L - 1, 0, :, :, 0, :, 0].set(sites.left_dn.swapaxes(1, 2))
    T = T.at[L - 1, L - 1, :, :, :, 0, 0].set(sites.right_dn.swapaxes(1, 2))
    T = T.at[L - 1, 1:-1, :, :, :, :, 0].set(jnp.moveaxis(sites.dn, 4, 2))

    def upright(tensors, first, last):
        # Exchange the up and the down leg in the lower half.
        return jnp.concatenate([tensors[:half], tensors[half:].swapaxes(first, last)])

    T = T.at[1:-1, 0, :, :, 0].set(upright(sites.left, 2, 4))
    T = T.at[1:-1, L - 1, :, :, :, 0].set(upright(sites.right, 2, 4))
    return T.at[1:-1, 1:-1].set(upright(sites.grid, 3, 6))
