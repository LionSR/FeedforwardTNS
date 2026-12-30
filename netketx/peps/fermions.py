"""Spinful electrons on a square lattice: charges, signs and the hopping of a pair of sites.

A site has the states ``n = down + 2 up``. In the purification of a thermal state it also holds an ancilla
``k``, a copy of the site, and has the 16 states ``n + 4 k``. See ``netketx.peps.electrons`` for the network.
"""

from math import isqrt

import jax.numpy as jnp
import numpy as np

#: Whether a state, or a charge in ``range(4)``, holds an odd number of electrons.
PARITY = np.array([0, 1, 1, 0])


def occupations(x):
    """States ``down + 2 up`` (samples, L, L) of configurations (..., 2 L**2) with all down orbitals first."""
    L = isqrt(x.shape[-1] // 2)
    down, up = jnp.moveaxis(x.reshape(-1, 2, L, L).astype(int), 1, 0)
    return down + 2 * up


def configurations(n):
    """The inverse of ``occupations``: configurations (samples, 2 L**2) of states (samples, L, L)."""
    return jnp.stack([n % 2, n // 2], axis=1).reshape(len(n), -1)


def charges(G, d=4):
    """Charges of the ``d`` states: the parity for ``G = 2``, the parity of each spin for ``G = 4``.

    An ancilla counts like the electrons.
    """
    n = np.arange(d)
    return {2: PARITY, 4: np.arange(4)}[G][n % 4 ^ n // 4]


def total_charge(n_down, n_up, G):
    return int(charges(G)[n_down % 2 + 2 * (n_up % 2)])


def left_parities(charge):
    """Parities (down, up) of the charges ``down + 2 up`` to the left in the row."""
    bits = jnp.stack([charge % 2, charge // 2])
    return (jnp.cumsum(bits, axis=-1) - bits) % 2


def string_labels(states, G, d=4):
    """States ``n + d q`` (L, L) with the charge ``q`` of the electrons to the left in the row."""
    down, up = left_parities(states % 4 ^ states // 4)
    return states + d * (down ^ up if G == 2 else down + 2 * up)


def hopping():
    """``sum_s c1_s^+ c2_s + h.c.`` on two sites, in the order (1 down, 1 up, 2 down, 2 up)."""
    lower, z = np.array([[0, 1], [0, 0]]), np.diag([1, -1])
    modes = []
    for k in range(4):
        factors = [z] * k + [lower] + [np.eye(2)] * (3 - k)
        out = np.eye(1)
        for factor in factors:
            out = np.kron(out, factor)
        modes.append(out)
    hop = sum(modes[s].T @ modes[s + 2] for s in range(2))
    # From the bits (1 down, 1 up, 2 down, 2 up) to the states n = down + 2 up of both sites.
    hop = (hop + hop.T).reshape((2,) * 8).transpose(1, 0, 3, 2, 5, 4, 7, 6)
    return hop.reshape((4,) * 4)


def electrons_per_spin(states):
    """The numbers of down and of up electrons of a configuration of the lattice."""
    return jnp.stack([jnp.sum(states % 2), jnp.sum(states // 2)])


def spin_order_sign(states):
    """Sign from row-major order of the sites to all down electrons before all up electrons."""
    n = states.reshape(-1)
    down, up = n % 2, n // 2
    return 1 - 2 * (jnp.sum((jnp.cumsum(up) - up) * down) % 2)
