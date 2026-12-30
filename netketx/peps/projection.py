r"""Projection of an electron state on the symmetries of an open square lattice.

The group holds the eight rotations and reflections of the square, each with and without an exchange of
the two spins. For a one-dimensional representation with characters :math:`\chi_g = \pm 1`,

.. math::

    \psi_\chi(n) = \sum_g \chi_g \, s_g(n) \, \psi(g n),

with the sign :math:`s_g` from the order of the electrons. A Hamiltonian that commutes with the group
acts on every term alone, so the local energy of the projected state is the average of those of the
configurations :math:`g n`, with the weights of the terms. One evaluation of the 16 configurations gives
the energy in every representation.
"""

import jax
import jax.numpy as jnp
import numpy as np

#: Characters of the generators: rotation by 90 degrees, reflection, exchange of the spins.
REPRESENTATIONS = tuple(
    (rotation, reflection, flip)
    for rotation in (1, -1)
    for reflection in (1, -1)
    for flip in (1, -1)
)


def _elements(L):
    """Orbital maps (16, 2 L**2) and characters (8, 16) in every representation."""
    sites = np.arange(L * L).reshape(L, L)
    maps, characters = [], []
    for flip in range(2):
        for reflection in range(2):
            for turns in range(4):
                image = np.rot90(sites.T if reflection else sites, turns).reshape(-1)
                both = image, image + L * L
                maps.append(np.concatenate(both[::-1] if flip else both))
                characters.append(
                    [a**turns * b**reflection * c**flip for a, b, c in REPRESENTATIONS]
                )
    return np.array(maps), np.array(characters).T


def images(x):
    """All images of a configuration ``x`` (2 L**2,) of NetKet, down before up, and their signs.

    Returns:
        (16, 2 L**2) occupations and (16,) signs.
    """
    L = round((x.shape[-1] / 2) ** 0.5)
    maps, _ = _elements(L)
    occupied = x > 0
    # The electron of orbital i moves to maps[g, i]: count the pairs that change their order.
    later = np.triu(np.ones((x.shape[-1],) * 2, bool), 1)
    pairs = occupied[:, None] & occupied & later
    crossed = maps[:, :, None] > maps[:, None, :]
    signs = 1 - 2 * (jnp.sum(pairs & crossed, axis=(1, 2)) % 2)
    moved = jax.vmap(lambda image: jnp.zeros_like(x).at[image].set(x))(maps)
    return moved, signs


def project(log_amplitudes, energies, signs, L):
    """Projected states on one configuration, from the values on its images.

    Returns:
        The ratio of the projected to the original amplitude and the local energy, for each of
        ``REPRESENTATIONS``. Samples of the original state need the weights ``abs(ratio) ** 2``.
    """
    _, characters = _elements(L)
    terms = characters * signs * jnp.exp(log_amplitudes - log_amplitudes[0]) / 16
    ratio = jnp.sum(terms, axis=1)
    return ratio, jnp.sum(terms * energies, axis=1) / ratio
