"""Local operators evaluated from the partial contractions of a tensor network."""

from functools import partial
from math import isqrt

from netket.hilbert import DoubledHilbert
from netket.operator import AbstractOperator
from netket.utils import HashablePartial
from netket.utils.dispatch import dispatch
from netket.vqs import MCState
from netket.vqs.mc import check_hilbert, get_local_kernel, get_local_kernel_arguments

from netketx._batch import in_chunks
from netketx.chains import pair_terms
from netketx.models import (
    FermionicPEPS,
    Lifted2DSBS,
    Lines2DSBS,
    MPSOpen,
    MPSPeriodic,
    SnakeSBS,
)
from netketx.models.peps import AbstractPEPSOpen
from netketx.models.utils import local_indices
from netketx.peps import electron_terms, patch_terms


@partial(dispatch, precedence=-1)
def network_terms(model: object, operator: AbstractOperator):
    """The terms of ``operator`` in the form that the ``network()`` of ``model`` contracts.

    Register a method for a model of your own to evaluate a ``NetworkOperator`` with it::

        @network_terms.dispatch
        def _(model: MyTensorNetwork, operator: AbstractOperator):
            return terms

    ``model.network(dtype, impl)`` must return a pytree with the method ``local_energies(states, terms)``.
    It gets the indices of the local states (samples, sites) and returns the local estimators (samples,).

    Returns:
        A pytree of arrays, with the constant of the operator.

    Raises:
        NotImplementedError: if the model has no such network, or the operator a term it does not cover.
    """
    raise NotImplementedError(
        f"{type(model).__name__} has no network() that evaluates operators."
    )


@network_terms.dispatch_multi(
    (MPSOpen, AbstractOperator),
    (MPSPeriodic, AbstractOperator),
    (Lines2DSBS, AbstractOperator),
    (Lifted2DSBS, AbstractOperator),
    (SnakeSBS, AbstractOperator),
)
def _(model, operator):
    return pair_terms(operator)


@network_terms.dispatch
def _(model: AbstractPEPSOpen, operator: AbstractOperator):
    return patch_terms(operator, isqrt(operator.hilbert.size))


@network_terms.dispatch
def _(model: FermionicPEPS, operator: AbstractOperator):
    return electron_terms(operator)


class NetworkOperator(AbstractOperator):
    r"""An operator whose local estimators the tensor network of a pure state evaluates in one go.

    It is the operator it wraps. Its estimator uses amplitude ratios from the partial contractions of the
    network, in place of one full contraction per connected configuration. The model of the state selects
    how, see ``network_terms``. Chains take terms on one and two sites. An open PEPS takes terms on single
    sites, on nearest or diagonal pairs, and on three sites of a plaquette of which they change at most two.
    A ``FermionicPEPS`` takes hopping between neighbours and products of densities.
    Pass it to ``MCState.expect`` or to a NetKet driver like any operator::

        driver = nk.driver.VMC_SR(NetworkOperator(hamiltonian), optimizer, ...)

    Args:
        operator: a NetKet operator that has, or converts to, local terms.
        dtype: precision of the contraction, by default that of the model. A state sampled in single
            precision can have its energies evaluated in double.
        impl: implementation of the contraction, an argument of the ``network()`` of the model.
    """

    def __init__(self, operator, *, dtype=None, impl="auto"):
        super().__init__(operator.hilbert)
        self._operator = operator
        self._terms = {}
        self.contraction_dtype = dtype
        self.impl = impl

    def terms(self, model):
        """The ``network_terms`` for ``model``. They are kept after the first call."""
        if model not in self._terms:
            self._terms[model] = network_terms(model, self._operator)
        return self._terms[model]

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


def _local_energies(network, states, terms):
    return network.local_energies(states, terms)


def _network_kernel(
    logpsi, variables, σ, terms, *, model, dtype, impl, chunk_size=None
):
    states, batch_shape = local_indices(model.hilbert, σ)
    network = model.apply(variables, dtype, impl, method=model.network)
    evaluate = in_chunks(_local_energies, (False, True, False), chunk_size)
    return evaluate(network, states, terms).reshape(batch_shape)


@dispatch
def get_local_kernel_arguments(vstate: MCState, Ô: NetworkOperator):  # noqa: F811
    check_hilbert(vstate.hilbert, Ô.hilbert)
    if isinstance(vstate.hilbert, DoubledHilbert):
        raise NotImplementedError(
            f"{type(Ô).__name__} does not cover density matrices."
        )
    return vstate.samples, Ô.terms(vstate.model)


def _kernel(vstate, Ô):
    options = dict(model=vstate.model, dtype=Ô.contraction_dtype, impl=Ô.impl)
    return HashablePartial(_network_kernel, **options)


@dispatch
def get_local_kernel(vstate: MCState, Ô: NetworkOperator):  # noqa: F811
    return _kernel(vstate, Ô)


@dispatch
def get_local_kernel(  # noqa: F811
    vstate: MCState, Ô: NetworkOperator, chunk_size: int
):
    # NetKet passes ``chunk_size`` to the kernel as a keyword.
    return _kernel(vstate, Ô)
