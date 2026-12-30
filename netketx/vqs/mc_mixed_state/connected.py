r"""The numerator of the local estimator of a density matrix.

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

from netketx.chains import pair_terms
from netketx.models import (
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
from netketx.peps import patch_terms
from netketx.peps.connected import covers, ratios


@partial(dispatch, precedence=-1)
def connected_sum(model: object, operator: AbstractOperator):
    r"""How ``model`` evaluates :math:`\sum_t \langle s|O|t\rangle \rho(t, s)` in one contraction.

    Register a method for a model of your own to make its energies and gradients faster::

        @connected_sum.dispatch
        def _(model: MyDensityMatrix, operator: AbstractOperator):
            return kernel, args

    Returns:
        A hashable function ``kernel`` and a pytree of arrays ``args``.
        ``kernel(variables, samples, args)`` returns ``value`` and ``lognorm`` (samples,), where the
        sum over ``t`` is ``value * exp(lognorm)``. It has a derivative with respect to the variables.
        ``samples`` are configurations (samples, sites) of the physical space.

        None if the model has no such contraction for the operator: then the estimators evaluate
        every connected configuration.
    """
    return


def _bonds(variables, samples, bonds, *, model):
    labels, _ = local_indices(model.hilbert, samples)
    tensors = (model.apply(variables, method=model.chain), bonds)
    value, lognorm = contract(
        open_chain_mixed_bonds, tensors, labels, log=model.log_mode
    )
    return value.astype(jnp.result_type(value, bonds)), lognorm


def _chains(variables, samples, terms, *, model):
    labels, _ = local_indices(model.hilbert, samples)
    network = model.apply(variables, None, "diagonal", method=model.network)
    energies = network.local_energies(labels, terms)
    # The diagonal is positive.
    return energies, network.log_amplitude(labels).real


def _pepdo(variables, samples, terms, *, model):
    labels, _ = local_indices(model.hilbert, samples)
    L = isqrt(labels.shape[-1])
    tensors = model.apply(variables, method=model.contracted_tensors)

    def one(qn):
        found = ratios(tensors, model.boundary_dim, qn, terms)
        value = terms.constant + sum(jnp.sum(r) for r in found.values())
        # The diagonal is positive.
        return value, model.apply(variables, qn, qn, method=model.log_element).real

    return jax.vmap(one)(labels.reshape(-1, L, L))


@connected_sum.dispatch
def _(model: PEPDOOpenSketched, operator: AbstractOperator):
    try:
        terms = patch_terms(operator, isqrt(operator.hilbert.size))
    except NotImplementedError:
        return None
    return (HashablePartial(_pepdo, model=model), terms) if covers(terms) else None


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


def local_value(value, lognorm, diagonal, is_raw):
    """The local estimator, where ``diagonal`` is the output of the model at (s, s)."""
    if is_raw:
        return value * jnp.exp(lognorm) / diagonal
    return value * jnp.exp(lognorm - diagonal)
