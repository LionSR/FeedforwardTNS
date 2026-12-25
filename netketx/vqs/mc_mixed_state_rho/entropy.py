"""Raw purity uses all cross pairs of two halves, not matched replica pairs."""

from functools import partial

import jax
import jax.numpy as jnp
import netket as nk

from ..mc_mixed_state.state import entropy, purity
from .state import MCMixedStateRho


@entropy.dispatch
def _entropy(state: MCMixedStateRho, chunk_size: int | None):
    stats = purity(state, chunk_size)
    mean = stats.mean
    return nk.stats.Stats(
        -jnp.log(mean),
        stats.error_of_mean / mean,
        stats.variance / mean**2,
        stats.tau_corr,
        stats.R_hat,
    ), stats


@purity.dispatch
def _purity(state: MCMixedStateRho, chunk_size: int | None):
    return _cross_pairs(
        state._apply_fun, state.variables, state.diagonal.samples, chunk_size
    )


@partial(jax.jit, static_argnames=("apply", "chunk_size"))
def _cross_pairs(apply, variables, samples, chunk_size):
    """Statistics of the mean over all pairs, for any chunk size.

    Both halves fluctuate, and every sample enters many pairs. To first order the
    error is that of the sum of the row means and the column means.
    """
    chains, _, sites = samples.shape
    left, right = jnp.split(samples.reshape(-1, sites), 2)

    def rho(x, y):
        return apply(variables, jnp.concatenate((x, y), axis=-1))

    right_diagonal = rho(right, right)

    def row(x):
        xy = rho(jnp.broadcast_to(x, right.shape), right)
        return ((xy.conj() / rho(x, x)) * (xy / right_diagonal)).real

    def reduce(x):
        ratios = jax.vmap(row)(x)
        return ratios.mean(axis=1), ratios.sum(axis=0)

    size = len(left)
    if chunk_size is not None:
        # As in NetKet, every device evaluates chunk_size rows at a time.
        size = min(chunk_size * jax.device_count(), size)
    full = len(left) - len(left) % size
    rows, columns = nk.jax.scan_append_reduce(
        reduce, left[:full].reshape(-1, size, sites), (True, False)
    )
    rows = rows.reshape(-1)
    if full < len(left):
        rest, total = reduce(left[full:])
        rows, columns = jnp.concatenate((rows, rest)), columns + total
    columns = columns / len(left)
    # Chains of the two halves are independent, so they can be added in pairs. An odd
    # number of chains does not split into halves; join them into one series.
    pairs = chains // 2 if chains % 2 == 0 else 1
    return nk.stats.statistics((rows + columns - rows.mean()).reshape(pairs, -1))
