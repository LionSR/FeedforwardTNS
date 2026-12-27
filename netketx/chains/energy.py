"""Local estimators of a product of chains from the partial products of every chain.

An operator with terms on one and two sites changes at most two sites of a chain. The ratios of all these
configurations follow from one pass over the chains in each direction, for any pairs of sites. Pairs that
are neighbours on a chain, or on different chains, cost nothing more. For others the pass continues from
one to the other.
"""

from dataclasses import dataclass
from functools import lru_cache, partial

import jax
import jax.numpy as jnp
import numpy as np

from netketx._terms import local_terms


@partial(
    jax.tree_util.register_dataclass,
    data_fields=["site", "pair", "site_diagonal", "pair_diagonal", "constant"],
    meta_fields=["sites", "pairs", "diagonal_sites", "diagonal_pairs"],
)
@dataclass(frozen=True)
class PairTerms:
    """Terms on one and two sites, with the diagonal parts apart.

    ``site`` (terms, d, d) and ``pair`` (terms, d * d, d * d) hold the matrix elements
    ``<current|O|replaced>`` off the diagonal, on the ``sites`` and ``pairs``.
    """

    site: jax.Array
    pair: jax.Array
    site_diagonal: jax.Array
    pair_diagonal: jax.Array
    constant: jax.Array
    sites: tuple
    pairs: tuple
    diagonal_sites: tuple
    diagonal_pairs: tuple


def pair_terms(operator):
    """Split a sum of local terms into ``PairTerms``.

    Args:
        operator: a NetKet operator that is a sum of local terms, see ``local_terms``.

    Raises:
        NotImplementedError: for another operator, or a term on three or more sites.
    """
    if (known := local_terms(operator)) is None:
        raise NotImplementedError(f"{type(operator)} has no known local terms.")
    local, constant = known
    d = operator.hilbert.local_size
    total = {1: {}, 2: {}}
    for sites, matrix in local:
        if len(sites) > 2:
            raise NotImplementedError(f"A term acts on {len(sites)} sites: {sites}.")
        if sites != tuple(sorted(sites)):
            sites = sites[::-1]
            matrix = (
                matrix.reshape(d, d, d, d).transpose(1, 0, 3, 2).reshape(d * d, d * d)
            )
        terms = total[len(sites)]
        terms[sites] = terms.get(sites, 0) + matrix

    def split(terms, size):
        diagonals = {k: np.diag(m) for k, m in terms.items() if np.any(np.diag(m))}
        rest = {k: m - np.diag(np.diag(m)) for k, m in terms.items()}
        rest = {k: m for k, m in rest.items() if np.any(m)}

        def stack(values, shape):
            values = np.array(list(values.values()), operator.dtype)
            return jnp.asarray(values.reshape(-1, *shape))

        return (
            stack(rest, (size, size)), tuple(rest), stack(diagonals, (size,)), tuple(diagonals)
        )  # fmt: skip

    site, sites, site_diagonal, diagonal_sites = split(total[1], d)
    pair, pairs, pair_diagonal, diagonal_pairs = split(total[2], d * d)
    return PairTerms(
        site, pair, site_diagonal, pair_diagonal, jnp.asarray(constant),
        sites, pairs, diagonal_sites, diagonal_pairs,
    )  # fmt: skip


@lru_cache(maxsize=32)
def _index(paths, sites, pairs):
    """Where the ratios of every term are in the tables of ``kernels.einsum.tables``.

    Returns:
        entries: the triples (chain, p, q) of all pairs that meet on a chain, sorted by distance.
        alone: for the sites, and the first and the second site of the pairs, the rows of the table of
            single positions to multiply, filled up with a row of ones.
        together: the same for the entries.
        flipped: whether the first site of the pair of an entry is at ``q``.
    """
    length = len(paths[0])
    where = {}
    for chain, path in enumerate(paths):
        for position, site in enumerate(path):
            if site >= 0:
                where.setdefault(site, {})[chain] = position
    ones = length * len(paths)

    def rows(places):
        return [position * len(paths) + chain for chain, position in places]

    def fill(lists, value):
        width = max(map(len, lists), default=0)
        return np.array([a + [value] * (width - len(a)) for a in lists], int).reshape(
            len(lists), width
        )

    entries, first, second = [], [], []
    for number, (i, j) in enumerate(pairs):
        a, b = where.get(i, {}), where.get(j, {})
        first.append(rows((c, p) for c, p in a.items() if c not in b))
        second.append(rows((c, p) for c, p in b.items() if c not in a))
        for chain in a.keys() & b.keys():
            p, q = a[chain], b[chain]
            entries.append((abs(q - p), chain, min(p, q), max(p, q), p > q, number))
    entries.sort()
    together = [[] for _ in pairs]
    for k, entry in enumerate(entries):
        together[entry[-1]].append(k)
    alone = [rows(where.get(i, {}).items()) for (i,) in sites]
    return (
        tuple((int(c), int(p), int(q)) for _, c, p, q, _, _ in entries),
        (fill(alone, ones), fill(first, ones), fill(second, ones)),
        fill(together, len(entries)),
        np.array([entry[4] for entry in entries], bool),
    )


def _product(table, rows):
    """Products of rows of a table that ends with a row of ones: (terms, ...)."""
    table = jnp.concatenate([table, jnp.ones_like(table[:1])])
    return jnp.prod(table[rows], axis=1)


def diagonal_energy(states, terms, d):
    """The local estimator of the diagonal parts of ``terms``, which no amplitude enters.

    Args:
        states: (samples, sites) indices of the ``d`` local states.
        terms: from ``pair_terms``.
    """
    # The samples can be stored in eight bits, too few for the joint labels of a pair.
    states = states.astype(jnp.int32)
    total = jnp.asarray(terms.constant, jnp.result_type(float, terms.constant))
    if terms.diagonal_sites:
        (i,) = np.array(terms.diagonal_sites).T
        n = np.arange(len(i))[:, None]
        total = total + jnp.sum(terms.site_diagonal[n, states[:, i].T], axis=0)
    if terms.diagonal_pairs:
        i, j = np.array(terms.diagonal_pairs).T
        n = np.arange(len(i))[:, None]
        label = states[:, i].T * d + states[:, j].T
        total = total + jnp.sum(terms.pair_diagonal[n, label], axis=0)
    return jnp.broadcast_to(total, (len(states),))


def _estimate(chains, states, terms, factors):
    d = chains.tensors.shape[2]
    samples = len(states)
    # The samples can be stored in eight bits, too few for the joint labels of a pair.
    states = states.astype(jnp.int32)
    total = diagonal_energy(states, terms, d)
    total = total.astype(jnp.result_type(total, chains.tensors))
    derivative = None
    if terms.sites or terms.pairs or factors:
        entries, alone, together, flipped = _index(
            chains.paths, terms.sites, terms.pairs
        )
        labels = chains.labels(states)
        single, joint, derivative = chains.kernel.tables(
            chains, labels, pairs=entries, factors=factors
        )
        single = single.reshape(-1, samples, d)
    if terms.sites:
        (i,) = np.array(terms.sites).T
        n = np.arange(len(i))[:, None]
        ratios = _product(single, alone[0])
        total = total + jnp.sum(terms.site[n, states[:, i].T] * ratios, axis=(0, 2))
    if terms.pairs:
        i, j = np.array(terms.pairs).T
        n = np.arange(len(i))[:, None]
        ratios = _product(single, alone[1])[..., :, None]
        ratios = ratios * _product(single, alone[2])[..., None, :]
        if entries:
            joint = jnp.where(
                flipped[:, None, None, None], joint.swapaxes(-1, -2), joint
            )
            ratios = ratios * _product(joint, together)
        label = states[:, i].T * d + states[:, j].T
        elements = terms.pair[n, label] * ratios.reshape(len(i), samples, d * d)
        total = total + jnp.sum(elements, axis=(0, 2))
    return total, derivative


def local_energy(chains, states, terms):
    r"""Local estimators :math:`\sum_{\sigma'} \langle\sigma|O|\sigma'\rangle \psi(\sigma')/\psi(\sigma)`.

    Args:
        chains: a ``Chains``.
        states: (samples, sites) indices of the local states.
        terms: from ``pair_terms``.

    Returns:
        (samples,).
    """
    return _estimate(chains, states, terms, False)[0]


def local_energy_and_factors(chains, states, terms=None):
    """``local_energy``, and the derivatives of the logarithm in the form of ``tables``.

    Without ``terms`` the energy is ``None``.
    """
    if terms is None:
        labels = chains.labels(states)
        return None, chains.kernel.tables(chains, labels, factors=True)[2]
    return _estimate(chains, states, terms, True)
