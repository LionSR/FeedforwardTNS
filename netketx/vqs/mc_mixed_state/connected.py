r"""The local estimator of a density matrix.

The mean of an operator is that of :math:`\sum_t \langle s|O|t\rangle \rho(t, s) / \rho(s, s)` over the
samples of :math:`\rho(s, s)`. Many models can add up all ``t`` at the cost of a few elements of
:math:`\rho`. ``connected_sum`` chooses how, and the values and all gradients of ``MCMixedState`` use it.
"""

from functools import partial
from math import isqrt

import jax
import jax.numpy as jnp
from netket.operator import AbstractOperator
from netket.utils import HashablePartial
from netket.utils.dispatch import dispatch

from netketx._terms import local_terms
from netketx.chains import diagonal_energy, pair_terms
from netketx.models import (
    FermionicPEPDO,
    Lifted2DSBDO,
    Lines2DSBDO,
    MPDOOpen,
    MPDOPeriodic,
    PEPDOOpenSketched,
    SnakeSBDO,
)
from netketx.models._chain import contract, open_chain_mixed_bonds
from netketx.models.utils import local_indices
from netketx.operator.bonds import bond_matrices
from netketx.peps import electron_terms, patch_terms
from netketx.peps.connected import covers, ratios
from netketx.peps.electron_density import local_energy
from netketx.peps.fermions import occupations


@partial(dispatch, precedence=-1)
def connected_sum(model: object, operator: AbstractOperator):
    r"""How ``model`` evaluates :math:`\sum_t \langle s|O|t\rangle \rho(t, s) / \rho(s, s)` in one contraction.

    Register a method for a model of your own to make its energies and gradients faster::

        @connected_sum.dispatch
        def _(model: MyDensityMatrix, operator: AbstractOperator):
            return kernel, args

    Diagonal operators with terms on at most two sites do not get here, because :math:`\rho` drops
    out of their estimators.

    Returns:
        A hashable function ``kernel`` and a pytree of arrays ``args``.
        ``kernel(variables, samples, args)`` returns the sums (samples,). It has a derivative with
        respect to the variables, which includes that of :math:`\rho(s, s)`. ``samples`` are
        configurations (samples, sites) of the physical space.

        None if the model has no such contraction for the operator: then the estimators evaluate
        every connected configuration.
    """
    return


def _bonds(variables, samples, bonds, *, model):
    labels, _ = local_indices(model.hilbert, samples)
    tensors = (model.apply(variables, method=model.chain), bonds)
    value, element, _ = contract(
        open_chain_mixed_bonds, tensors, labels, labels, log=model.log_mode
    )
    # Average in the precision of the operator.
    return (value / element).astype(jnp.result_type(value, bonds))


def _chains(variables, samples, terms, *, model):
    labels, _ = local_indices(model.hilbert, samples)
    network = model.apply(variables, None, "diagonal", method=model.network)
    return network.local_energies(labels, terms)


def _pepdo(variables, samples, terms, *, model):
    labels, _ = local_indices(model.hilbert, samples)
    L = isqrt(labels.shape[-1])
    tensors = model.apply(variables, method=model.contracted_tensors)

    def one(qn):
        found = ratios(tensors, model.boundary_dim, qn, terms)
        return terms.constant + sum(jnp.sum(r) for r in found.values())

    return jax.vmap(one)(labels.reshape(-1, L, L))


@connected_sum.dispatch
def _(model: PEPDOOpenSketched, operator: AbstractOperator):
    try:
        terms = patch_terms(operator, isqrt(operator.hilbert.size))
    except NotImplementedError:
        return None
    return (HashablePartial(_pepdo, model=model), terms) if covers(terms) else None


def _electrons(variables, samples, terms, *, model):
    tensors = model.apply(variables, method=model.contracted_tensors)
    return jax.vmap(lambda n: local_energy(tensors, n, terms, model.chi))(
        occupations(samples)
    )


@connected_sum.dispatch
def _(model: FermionicPEPDO, operator: AbstractOperator):
    try:
        return HashablePartial(_electrons, model=model), electron_terms(operator)
    except NotImplementedError:
        return None


@connected_sum.dispatch_multi(
    (MPDOOpen, AbstractOperator),
    (MPDOPeriodic, AbstractOperator),
    (Lines2DSBDO, AbstractOperator),
    (Lifted2DSBDO, AbstractOperator),
    (SnakeSBDO, AbstractOperator),
)
def _(model, operator):
    if getattr(model, "L", None) not in (None, operator.hilbert.size):
        return None
    if isinstance(model, MPDOOpen):
        # One pass is enough for neighbours on one open chain.
        bonds = bond_matrices(operator)
        if bonds is not None:
            return HashablePartial(_bonds, model=model), bonds
    try:
        return HashablePartial(_chains, model=model), pair_terms(operator)
    except NotImplementedError:
        return None


def _diagonal(variables, samples, terms, *, hilbert):
    labels, _ = local_indices(hilbert, samples)
    return diagonal_energy(labels, terms, hilbert.local_size)


def _is_diagonal(matrix):
    row, column = matrix.nonzero()
    return (row == column).all()


def local_rule(model, operator):
    """The kernel and the arguments of ``connected_sum``, or those of a diagonal operator."""
    # ``pair_terms`` needs one local size for all sites.
    known = local_terms(operator) if hasattr(operator.hilbert, "local_size") else None
    if known is not None and all(_is_diagonal(matrix) for _, matrix in known[0]):
        try:
            terms = pair_terms(operator)
        except NotImplementedError:  # A term on more than two sites.
            pass
        else:
            return HashablePartial(_diagonal, hilbert=operator.hilbert), terms
    return connected_sum(model, operator)
