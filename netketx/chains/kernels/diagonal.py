r"""Elements of a density matrix around its diagonal, one layer after the other.

The site tensors are those of the Kraus form, (chains, length, d, D, D, K), and a sample ``s`` stands for the
element :math:`\rho(s, s)`. The tables hold the ratios :math:`\rho(t, s) / \rho(s, s)` for one or two sites of
the row ``t`` replaced, which is all that the estimator of :math:`\mathrm{tr}(\rho O)` needs.

A step costs ``2 d D**3 K`` per sample. The chain of all ``d * d`` pairs of states (``double``) needs
``d**2 D**4``. The environment has the bond of the row before the one of the column, as one axis.
"""

import jax
import jax.numpy as jnp

from . import einsum


def _ends(chains, samples):
    return chains.ends(samples, chains.tensors.shape[3] ** 2)


def _append(environment, sites, states):
    """Append a site (chains, d, D, D, K) with the column ``states`` and every row state."""
    D = sites.shape[2]
    environment = environment.reshape(*environment.shape[:3], D, D)
    column = jnp.einsum(
        "cnrax,csxyk->cnrsayk", environment, sites.conj(), precision="highest"
    )
    column = einsum.pick(column, states)
    opened = jnp.einsum("cnrayk,csabk->cnrsby", column, sites, precision="highest")
    return opened.reshape(*opened.shape[:4], D * D)


# The reverse mode computes the contraction of the column again. Its Kraus leg makes it large.
_forward = jax.checkpoint(_append)


def _backward(environment, sites, states):
    return _forward(environment, sites.swapaxes(2, 3), states)


def log_amplitude(chains, states):
    r"""Complex logarithms of :math:`\rho(s, s)`, which is positive."""
    return einsum.fold(chains, states, _ends(chains, len(states)), _forward)


def tables(chains, labels, *, pairs=(), factors=False):
    """``einsum.tables`` with the states of the row replaced."""
    if factors:
        raise NotImplementedError("Differentiate log_amplitude instead.")
    end = _ends(chains, labels.shape[-1])
    return einsum.replacements(chains.tensors, labels, end, _forward, _backward, pairs)
