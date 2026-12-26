"""Local operators evaluated from the partial products of string-bond states and MPS."""

from netket.hilbert import DoubledHilbert
from netket.operator import AbstractOperator
from netket.utils import HashablePartial
from netket.utils.dispatch import dispatch
from netket.vqs import MCState
from netket.vqs.mc import check_hilbert, get_local_kernel, get_local_kernel_arguments

from netketx._batch import in_chunks
from netketx.chains import local_energy, pair_terms
from netketx.models.utils import local_indices


class PairOperator(AbstractOperator):
    r"""A sum of terms on single sites and on pairs of sites, near or far, on any lattice.

    It is the operator it wraps. Its local estimator uses the amplitude ratios of ``netketx.chains``: one
    pass over the chains in each direction per sample in place of one contraction per connected
    configuration. The state must have a ``network()`` of chains. Pass it to ``MCState.expect`` or to a
    NetKet driver like any operator::

        driver = nk.driver.VMC_SR(PairOperator(hamiltonian), optimizer, ...)

    Args:
        operator: a NetKet operator that has, or converts to, local terms.
        dtype: precision of the contraction, by default that of the model.
        impl: implementation of the contractions, see ``netketx.chains.kernels``.
    """

    def __init__(self, operator, *, dtype=None, impl="auto"):
        super().__init__(operator.hilbert)
        self._operator = operator
        self.contraction_dtype = dtype
        self.impl = impl
        self.terms = pair_terms(operator)
        self.constant = self.terms.constant

    @property
    def dtype(self):
        return self._operator.dtype

    @property
    def is_hermitian(self):
        return self._operator.is_hermitian

    def to_local_operator(self):
        operator = self._operator
        # Only Hamiltonians with a class of their own have the conversion.
        convert = getattr(operator, "to_local_operator", None)
        return operator if convert is None else convert()


def _pair_kernel(logpsi, variables, σ, args, *, model, dtype, impl, chunk_size=None):
    terms, constant = args
    states, batch_shape = local_indices(model.hilbert, σ)
    network = model.apply(variables, dtype, impl, method=model.network)
    energies = in_chunks(local_energy, (False, True, False), chunk_size)(
        network, states, terms
    )
    return energies.reshape(batch_shape) + constant


@dispatch
def get_local_kernel_arguments(vstate: MCState, Ô: PairOperator):  # noqa: F811
    check_hilbert(vstate.hilbert, Ô.hilbert)
    if isinstance(vstate.hilbert, DoubledHilbert):
        raise NotImplementedError("PairOperator does not cover density matrices.")
    return vstate.samples, (Ô.terms, Ô.constant)


def _kernel(vstate, Ô):
    options = dict(model=vstate.model, dtype=Ô.contraction_dtype, impl=Ô.impl)
    return HashablePartial(_pair_kernel, **options)


@dispatch
def get_local_kernel(vstate: MCState, Ô: PairOperator):  # noqa: F811
    return _kernel(vstate, Ô)


@dispatch
def get_local_kernel(  # noqa: F811
    vstate: MCState, Ô: PairOperator, chunk_size: int
):
    # NetKet passes ``chunk_size`` to the kernel as a keyword.
    return _kernel(vstate, Ô)
