"""Local operators evaluated from the boundary environments of a PEPS."""

import jax.numpy as jnp
from netket.operator import AbstractOperator
from netket.utils import HashablePartial
from netket.utils.dispatch import dispatch
from netket.vqs import MCState
from netket.vqs.mc import check_hilbert, get_local_kernel, get_local_kernel_arguments

from netketx._batch import map_samples
from netketx.peps import patch_terms


class PatchOperator(AbstractOperator):
    r"""A sum of terms on single sites, nearest or diagonal pairs and triangles of an open square lattice.

    It is the operator it wraps. Its local estimator uses the amplitude ratios of
    ``netketx.peps``: one pair of boundary sweeps per sample in place of one contraction per
    connected configuration. A term on a triangle must change at most two sites at once, as the
    chirality of three spins 1/2 does. The state must be an open PEPS. Pass it to
    ``MCState.expect`` or to a NetKet driver like any operator::

        driver = nk.driver.VMC_SR(PatchOperator(hamiltonian), optimizer, ...)

    Args:
        operator: a NetKet operator that has, or converts to, local terms.
        dtype: precision of the contraction, by default that of the model. A state sampled in single
            precision can have its energies evaluated in double.
    """

    def __init__(self, operator, *, dtype=None):
        super().__init__(operator.hilbert)
        if not hasattr(operator, "operators"):
            operator = operator.to_local_operator()
        self._operator = operator
        self.contraction_dtype = dtype
        self.terms = patch_terms(operator, round(operator.hilbert.size**0.5))
        self.constant = jnp.asarray(operator.constant)

    @property
    def dtype(self):
        return self._operator.dtype

    @property
    def is_hermitian(self):
        return self._operator.is_hermitian

    def to_local_operator(self):
        return self._operator


def _local_energy(network, qn, terms):
    return network.local_energy(qn, terms)


def _patch_kernel(logpsi, variables, σ, args, *, model, dtype, chunk_size=None):
    terms, constant = args
    network = model.apply(variables, dtype, method=model.network)
    batched = map_samples(_local_energy, (False, True, False), chunk_size)
    energies = batched(network, model.labels(σ.reshape(-1, σ.shape[-1])), terms)
    return energies.reshape(σ.shape[:-1]) + constant


@dispatch
def get_local_kernel_arguments(vstate: MCState, Ô: PatchOperator):  # noqa: F811
    check_hilbert(vstate.hilbert, Ô.hilbert)
    return vstate.samples, (Ô.terms, Ô.constant)


def _kernel(vstate, Ô):
    return HashablePartial(_patch_kernel, model=vstate.model, dtype=Ô.contraction_dtype)


@dispatch
def get_local_kernel(vstate: MCState, Ô: PatchOperator):  # noqa: F811
    return _kernel(vstate, Ô)


@dispatch
def get_local_kernel(  # noqa: F811
    vstate: MCState, Ô: PatchOperator, chunk_size: int
):
    # NetKet passes ``chunk_size`` to the kernel as a keyword.
    return _kernel(vstate, Ô)
