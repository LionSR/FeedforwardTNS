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


def _border_groups(rows, columns, L):
    """Sites that lack the same bonds, with the index that removes these bonds."""
    groups = {}
    for x in range(rows):
        for y in range(columns):
            missing = x == 0, y == 0, y == L - 1, x == L - 1
            groups.setdefault(missing, []).append(x * columns + y)
    whole, first = slice(None), slice(0, 1)
    return [
        (np.array(sites), tuple(first if m else whole for m in missing))
        for missing, sites in groups.items()
    ]


def site_overlaps(prepare, arrays, used, dtype, *, L, padded):
    """The kernel (n, n) of n samples, summed over the sites.

    Args:
        prepare: a function of the environments (n, *between, *bonds) and the states (n, *between) of
            one site and of its ``used``. It returns the rows of the site and the states in which rows
            overlap, or None if all do.
        arrays: environments (n, rows, columns, *between, *bonds) and states (n, rows, columns, *between).
        used: (rows, columns, d, *bonds), one for the entries of the tensors that are parameters.
        dtype: precision of the sum over the sites. The products are at least in single precision.
        L: linear size of the lattice, of which ``rows`` and ``columns`` can be the upper left part.
        padded: whether the bonds are (up, left, right, down) and a missing one has only the index 0.
    """
    rows, columns = arrays[1].shape[1:3]
    d = used.shape[2]
    groups = [(np.arange(rows * columns), ())]
    if padded:
        groups = _border_groups(rows, columns, L)
    mesh = jax.sharding.get_abstract_mesh()
    devices = mesh.shape.get("S", 1)

    def local(arrays, used):
        environments, states = (
            a.reshape(len(a), rows * columns, *a.shape[3:]) for a in arrays
        )
        used = used.reshape(rows * columns, *used.shape[2:])
        kernel = jnp.zeros_like(
            environments, shape=(len(states) * devices,) * 2, dtype=dtype
        )

        def add(cut, kernel, sites):
            """Every device adds one of the ``sites``, or nothing for the index -1."""
            E, state = environments[:, sites], states[:, sites]
            mask = used[sites]
            if cut:
                E, mask = E[(..., *cut)], mask[(..., *cut)]
            mine = 0
            if devices > 1:
                E, state = (
                    jax.lax.all_to_all(a, "S", 1, 0, tiled=True) for a in (E, state)
                )
                mine = jax.lax.axis_index("S")
            E, state = prepare(E[:, 0], state[:, 0], mask[mine])
            if devices > 1:
                E = E * (sites[mine] >= 0).astype(E.real.dtype)
            return _add_site(kernel, E, state, d), None

        for sites, cut in groups:
            idle = np.full(-len(sites) % devices, -1)
            sites = np.concatenate([sites, idle]).reshape(-1, devices)
            kernel, _ = jax.lax.scan(partial(add, cut), kernel, jnp.asarray(sites))
        if devices > 1:
            kernel = jax.lax.psum(kernel, "S")
        return jnp.tril(kernel) + jnp.tril(kernel, -1).conj().T

    if devices == 1:
        return local(arrays, used)
    samples, copies = PartitionSpec("S"), PartitionSpec()
    return jax.shard_map(
        local,
        mesh=mesh,
        in_specs=(samples, copies),
        out_specs=copies,
        axis_names={"S"},
    )(arrays, used)
