"""Hopping and density terms of electrons on an open square lattice, from NetKet's operators."""

from dataclasses import dataclass
from functools import partial
from math import isqrt

import jax
import jax.numpy as jnp
import numpy as np
from netket.operator import FermiHubbardJax, FermionOperator2nd


@partial(
    jax.tree_util.register_dataclass,
    data_fields=["rows", "columns", "potential", "interaction", "constant"],
    meta_fields=[],
)
@dataclass(frozen=True)
class ElectronTerms:
    r"""The terms :math:`\sum t_{ij\sigma} (c^\dagger_{i\sigma} c_{j\sigma} + h.c.) + \sum v_a n_a + \sum w_{ab} n_a n_b`.

    Args:
        rows: (L, 2, L - 1), the hopping of the down and of the up electrons between the neighbours of a row.
        columns: the same between the neighbours of a column, with the columns first.
        potential: (2 L**2,), for the orbitals ``a`` in the order of NetKet: all down orbitals first.
        interaction: (2 L**2, 2 L**2).
        constant: added to every local estimator.
    """

    rows: jax.Array
    columns: jax.Array
    potential: jax.Array
    interaction: jax.Array
    constant: jax.Array

    def diagonal(self, n):
        """The terms without hopping, for sites (L, L) in the states ``down + 2 up``."""
        x = jnp.concatenate([(n % 2).reshape(-1), (n // 2).reshape(-1)])
        x = x.astype(self.potential.dtype)
        return self.constant + x @ self.potential + x @ self.interaction @ x


def _matrices(operator):
    """The hopping, potential and interaction of a sum of products of ``c^+ c``, and its constant."""
    size = operator.hilbert.size
    hopping, interaction = np.zeros((2, size, size), complex)
    constant = 0
    if isinstance(operator, FermiHubbardJax):
        # NetKet keeps no list of terms, but one row of created orbitals for every destroyed one.
        orbitals = size // 2
        data = operator._operator_data
        index, created, weights = data["offdiag"][2, (0, 1)]
        index, created, weights = map(np.asarray, (index.todense(), created, weights))
        for j in range(orbitals):
            for i, weight in zip(
                created[index[j], :, 0], weights[index[j]], strict=True
            ):
                for spin in (0, orbitals):
                    hopping[i + spin, j + spin] += weight
        onsite = np.asarray(data["mixed_diag"][4, ((1, 0),)][2])
        interaction[:orbitals, orbitals:] = onsite
        return hopping, interaction, constant
    ordered = operator.to_normal_order()
    for term, weight in zip(ordered.terms, ordered.weights, strict=True):
        match term:
            case ():
                constant += weight
            case ((i, 1), (j, 0)):
                hopping[i, j] += weight
            case ((i, 1), (j, 1), (k, 0), (l, 0)) if {i, j} == {k, l}:
                # c_i^+ c_j^+ c_i c_j = -n_i n_j
                interaction[i, j] += -weight if i == k else weight
            case _:
                raise NotImplementedError(
                    f"A PEPS of electrons has no rule for {term}."
                )
    return hopping, interaction, constant


def electron_terms(operator):
    """The ``ElectronTerms`` of a ``FermionOperator2nd`` or ``FermiHubbardJax`` on an open square lattice.

    Raises:
        NotImplementedError: for hopping beyond nearest neighbours, between the spins or with a phase, and for
            interactions that move electrons.
    """
    if not isinstance(operator, FermionOperator2nd | FermiHubbardJax):
        raise NotImplementedError(
            f"A PEPS of electrons has no rule for {type(operator).__name__}."
        )
    size = operator.hilbert.size
    L = isqrt(size // 2)
    hopping, interaction, constant = _matrices(operator)
    if any(np.any(np.imag(a)) for a in (hopping, interaction, constant)):
        raise NotImplementedError("A PEPS of electrons takes real terms only.")
    hopping, interaction, constant = hopping.real, interaction.real, np.real(constant)
    if not np.allclose(hopping, hopping.T):
        raise NotImplementedError("The hopping must be symmetric.")
    potential = np.diag(hopping).copy()
    remaining = hopping - np.diag(potential)
    orbitals = np.arange(size).reshape(2, L, L)
    found = []
    # Rows are (spin, y, x, x + 1), columns (spin, y, y + 1, x).
    for first, second in (
        (orbitals[:, :, :-1], orbitals[:, :, 1:]),
        (orbitals[:, :-1], orbitals[:, 1:]),
    ):
        found.append(remaining[first, second])
        remaining[first, second] = remaining[second, first] = 0
    if np.any(remaining):
        raise NotImplementedError(
            "A PEPS of electrons takes hopping between nearest neighbours of equal spin only."
        )
    rows, columns = found
    arrays = rows.swapaxes(0, 1), columns.transpose(2, 0, 1), potential, interaction
    return ElectronTerms(*map(jnp.asarray, arrays), jnp.asarray(float(constant)))
