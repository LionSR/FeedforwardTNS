r"""Overlaps of the rows of a sampled Jacobian, the kernel of the stochastic reconfiguration of a PEPS.

.. math::

    K_{\sigma \sigma'} = \sum_x \delta_{\sigma_x, \sigma'_x} (E^x E^{x \dagger})_{\sigma \sigma'}

The products of the matrices :math:`E^x`, with one row per sample, take nearly all the time of the
reconfiguration. Three parts of them are not needed. Samples in different states do not overlap. The
kernel is Hermitian, so one triangle is enough. The bonds that a site at the border lacks are padding.

Several devices share the sites and not the samples: each forms the whole kernel for some of the sites,
and one sum over the devices completes it. The environments move between the devices site by site, so no
device ever holds all of them.
"""

from functools import partial

import jax
import jax.numpy as jnp
import numpy as np
from jax.sharding import PartitionSpec

from netketx.peps.kernels.einsum import wide


def _lower_product(E):
    """``E @ E^dagger`` in at least single precision. Only the lower triangle is defined."""
    E = wide(E)
    if not jnp.iscomplexobj(E):
        zeros = jnp.zeros((len(E), len(E)), E.dtype)
        return jax.lax.linalg.symmetric_product(E, zeros)
    # Two real products of half the work of the complex one.
    cross = jnp.matmul(E.imag, E.real.T, precision="highest")
    even = _lower_product(jnp.concatenate([E.real, E.imag], axis=1))
    return jax.lax.complex(even, cross - cross.T)


def _add_masked(kernel, E, states):
    product = _lower_product(E).astype(kernel.dtype)
    return kernel + product * (states[:, None] == states)


def _add_sectors(width, kernel, E, states):
    """For two states, neither with more than ``width`` samples.

    Sorted by their state, the samples of one state are the first or the last rows, and these two groups
    of rows do not overlap. The sort keeps the order within a state, so a lower triangle stays one.
    """
    order = jnp.argsort(states)
    for state, rows in enumerate((order[:width], order[-width:])):
        inside = (states[rows] == state).astype(E.real.dtype)
        product = _lower_product(E[rows] * inside[:, None]).astype(kernel.dtype)
        kernel = kernel.at[rows[:, None], rows].add(product)
    return kernel


def _add_site(kernel, E, states, d):
    if states is None:
        return kernel + _lower_product(E).astype(kernel.dtype)
    n = len(states)
    # Independent samples of a state with probability 1/2 exceed this width at about sqrt(n) / 8
    # standard deviations, so the general sum is rarely needed.
    width = n // 2 + n // 16
    if d != 2 or width >= n:
        return _add_masked(kernel, E, states)
    ones = jnp.sum(states == 1)
    fits = (ones <= width) & (n - ones <= width)
    sectors = partial(_add_sectors, width)
    return jax.lax.cond(fits, sectors, _add_masked, kernel, E, states)


def split_sites(array, L, bonds=True):
    """The sites that lack the same bonds as one array each, without the entries of these bonds.

    Args:
        array: (rows, columns, ...). With ``bonds`` its last axes are the bonds up, left, right and down, of
            which a missing one has only the index 0.
        L: linear size of the lattice, of which ``rows`` and ``columns`` can be the upper left part.

    Returns:
        A tuple of arrays (sites, ...).
    """
    rows, columns = array.shape[:2]
    groups = {}
    for x in range(rows):
        for y in range(columns):
            missing = x == 0, y == 0, y == L - 1, x == L - 1
            groups.setdefault(missing, []).append(x * columns + y)
    array = array.reshape(rows * columns, *array.shape[2:])
    return tuple(
        array[np.array(sites)][
            (..., *(slice(1 if m else None) for m in missing)) if bonds else ...
        ]
        for missing, sites in groups.items()
    )


def site_overlaps(prepare, environments, states, used, dtype):
    """The kernel (n, n) of n samples, summed over the sites.

    Args:
        prepare: a function of the environments (n, *between, *bonds) and the states (n, *between) of
            one site and of its ``used``. It returns the rows of the site and the states in which rows
            overlap, or None if all do.
        environments: a tuple of arrays (n, sites, *between, *bonds) from ``split_sites``.
        states: the same of arrays (n, sites, *between).
        used: the same of arrays (sites, d, *bonds), one for the entries of the tensors that are parameters.
        dtype: precision of the sum over the sites. The products are at least in single precision.
    """
    d = used[0].shape[1]
    mesh = jax.sharding.get_abstract_mesh()
    devices = mesh.shape.get("S", 1)

    def local(environments, states, used):
        kernel = jnp.zeros_like(
            environments[0], shape=(len(states[0]) * devices,) * 2, dtype=dtype
        )

        def add(group, kernel, sites):
            """Every device adds one of the ``sites``, or nothing for the index -1."""
            environments, states, used = group
            E, state = environments[:, sites], states[:, sites]
            mine = 0
            if devices > 1:
                E, state = (
                    jax.lax.all_to_all(a, "S", 1, 0, tiled=True) for a in (E, state)
                )
                mine = jax.lax.axis_index("S")
            E, state = prepare(E[:, 0], state[:, 0], used[sites[mine]])
            if devices > 1:
                E = E * (sites[mine] >= 0).astype(E.real.dtype)
            return _add_site(kernel, E, state, d), None

        for group in zip(environments, states, used, strict=True):
            count = len(group[2])
            idle = np.full(-count % devices, -1)
            sites = np.concatenate([np.arange(count), idle]).reshape(-1, devices)
            kernel, _ = jax.lax.scan(partial(add, group), kernel, jnp.asarray(sites))
        if devices > 1:
            kernel = jax.lax.psum(kernel, "S")
        return jnp.tril(kernel) + jnp.tril(kernel, -1).conj().T

    if devices == 1:
        return local(environments, states, used)
    samples, copies = PartitionSpec("S"), PartitionSpec()
    return jax.shard_map(
        local,
        mesh=mesh,
        in_specs=(samples, samples, copies),
        out_specs=copies,
        axis_names={"S"},
    )(environments, states, used)
