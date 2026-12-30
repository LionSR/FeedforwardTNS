r"""Electrons on an open square lattice, contracted in blocks of conserved parities.

Every site tensor conserves a charge, see ``netketx.peps.z2``: the parity of the electrons, or that of
each spin. For a fixed configuration the bonds form a planar network. The only fermionic signs come
from the lines of the electrons, which leave the lattice within their row and cross the upper bonds of
the sites to their right:

.. math::

    \psi(n) = \sum_{\text{bonds}} \prod_{y,x} A^{yx}_{n_{yx}} \, (-1)^{p_\mathrm{up}(y,x) \, q_{yx}},

with the parity :math:`p_\mathrm{up}` of the upper bond and :math:`q_{yx}` of the electrons to the left in
the row. This is an amplitude in row-major order of the sites, and a hop within a pair of neighbours
changes :math:`q` on the pair alone. Vertical pairs are neighbours in the network reflected about its
diagonal. It describes the same state, in reversed column-major order, once the physical leg is moved
across the upper and the left bond.

One change of variables makes the total charge of every selected tensor zero whatever the
configuration: with the charge ``q`` to the left, the bond on the left of a site is renumbered by
``c -> c ^ q`` and that on its right by ``c -> c ^ q ^ c(n)``. The electron of a site then leaves through
its right bond, and the last bond of a row carries the charge of the row.

The purification of a thermal state has 16 states ``n + 4 k`` per site, with an ancilla ``k`` that holds
electrons as well. In the network of the rows the ancilla comes before the electrons of its site, and in the
reflected one behind them. A hop then passes the ancilla of the right site of the pair in both.
"""

from dataclasses import dataclass, field

import jax
import jax.numpy as jnp
import numpy as np

from . import z2
from .boundary import complex_log, normalize, overlap, select
from .fermions import PARITY, charges, hopping, occupations, string_labels


def _lower(n, up, left, right, G, d):
    """Charge of the lower bond of a stored tensor of the state ``n``. The last site adds the total."""
    return up ^ left ^ right ^ charges(G, d)[n]


def used(L, D, total, G, d=4):
    """Entries (L, L, d, G, G, G, D / G, ...) that an open boundary leaves."""
    h = D // G
    n, up, left, right, a, b, c, e = np.indices((d, G, G, G, h, h, h, h))
    mask = np.ones((L, L, *n.shape), bool)
    lower = np.broadcast_to(_lower(n, up, left, right, G, d), mask.shape).copy()
    lower[-1, -1] ^= total
    mask[0] &= (up == 0) & (a == 0)
    mask[:, 0] &= (left == 0) & (b == 0)
    mask[:, -1] &= (right == 0) & (c == 0)
    mask[-1] &= (lower[-1] == 0) & (e == 0)
    return mask


def pack_sites(tensors, total, G):
    """Stored tensors from dense ones (L, L, d, D, D, D, D). Index ``i`` has the charge ``i % G``."""
    L, _, d, D = tensors.shape[:4]
    out = np.zeros((L, L, d, G, G, G, *(D // G,) * 4), tensors.dtype)
    lower = _lower(*np.indices((d, G, G, G)), G, d)
    for y, x, n, a, b, c in np.ndindex(L, L, d, G, G, G):
        below = lower[n, a, b, c] ^ (total if y == x == L - 1 else 0)
        out[y, x, n, a, b, c] = tensors[y, x, n, a::G, b::G, c::G, below::G]
    return out


def _renumber(tensors, total):
    """Tensors (L, L, d G, G, G, G, ...) of zero charge, for the states ``n + d q``."""
    d, G = tensors.shape[2:4]
    q, n, up, left, right = np.indices((G, d, G, G, G)).reshape(5, d * G, G, G, G)
    right = right ^ q ^ charges(G, d)[n]
    out = tensors[:, :, n, up, left ^ q, right]
    out = out.at[-1, -1].set(tensors[-1, -1, n, up, left ^ q, right ^ total])
    sign = jnp.asarray(1 - 2 * (PARITY[up] * PARITY[q]), out.dtype)
    return out * sign[..., None, None, None, None]


def _turn(tensors, total):
    """Stored tensors of the network reflected about its diagonal, for vertical pairs."""
    d, G = tensors.shape[2:4]
    # The reflected tensor has its upper bond from the left one, and so on.
    n, up, left, right = np.indices((d, G, G, G))
    lower = _lower(n, up, left, right, G, d)
    out = tensors[:, :, n, left, up, lower]
    out = out.at[-1, -1].set(tensors[-1, -1, n, left, up, lower ^ total])
    crossed = PARITY[charges(G, d)[n]] * (PARITY[up] + PARITY[left]) % 2
    # The ancilla moves behind the electrons of its site.
    crossed = (crossed + PARITY[n % 4] * PARITY[n // 4]) % 2
    out = out * jnp.asarray(1 - 2 * crossed, out.dtype)[..., None, None, None, None]
    return out.transpose(1, 0, 2, 3, 4, 5, 7, 6, 9, 8)


def _boundaries(rows, chi):
    """Boundaries above and below every row, and the logarithms of their norms."""
    L, G, D = len(rows), rows.shape[2], rows.shape[2] * rows.shape[-1]
    upside_down = z2.permute(rows[::-1], "ulrd->dlru")

    def absorb(boundaries, pair):
        new, lognorm = jax.vmap(z2.absorb_row)(boundaries, pair)
        return new, (boundaries, lognorm)

    start = jnp.stack([z2.trivial_boundary(L, chi, D, G, rows)] * 2)
    pairs = jnp.stack([rows, upside_down], 1)[:-1]
    last, (before, lognorms) = jax.lax.scan(absorb, start, pairs)
    both = jnp.concatenate([before, last[None]])
    logs = jnp.concatenate([jnp.zeros_like(lognorms[:1]), jnp.cumsum(lognorms, 0)])
    return both[:, 0], both[::-1, 1], logs[:, 0] + logs[::-1, 1]


def _environments(top, row, bottom, chi):
    """Normalized environments left and right of every column, and the logarithms of their norms."""
    G = row.shape[1]
    closed = z2.end(chi, G * row.shape[-1], G, row)

    def to_right(left, column):
        new, lognorm = normalize(z2.move_right(left, *column))
        return new, (left, lognorm)

    def to_left(right, column):
        new, lognorm = normalize(z2.move_left(right, *column))
        return new, (right, lognorm)

    columns = top, row, bottom
    last, (lefts, forward) = jax.lax.scan(to_right, closed, columns)
    _, (rights, backward) = jax.lax.scan(to_left, closed, columns, reverse=True)
    return lefts, rights, overlap(last, closed), forward, backward


HOP = hopping().astype(np.float32)


def _row_hopping(top, tensors, states, bottom, lefts, rights, logs, reverse):
    """``sum <n|c1^+ c2 + h.c.|n'> psi(n') / psi(n)`` over the horizontal pairs of a row.

    An electron of one spin can hop in one direction at most, so a pair has two connected states.
    """
    forward, backward = logs
    G = tensors.shape[2]
    d = tensors.shape[1] // G
    charge = jnp.asarray(charges(G, d))
    x = jnp.arange(len(states) - 1)
    a, b, q = states[:-1] % d, states[1:] % d, states[:-1] // d
    flip = jnp.array([1, 2])[:, None]
    new_a, new_b = a ^ flip, b ^ flip
    old, new = (a % 4, b % 4), (new_a % 4, new_b % 4)
    hop = jnp.asarray(HOP)
    element = hop[*old[::-1], *new[::-1]] if reverse else hop[*old, *new]
    element = element * (1 - 2 * jnp.asarray(PARITY)[b // 4])
    left_site = tensors[x, new_a + d * q]
    right_site = tensors[x + 1, new_b + d * (q ^ charge[new_a])]

    def pair(left, right, tops, bottoms, first, second, old):
        def one(first, second):
            moved = z2.move_right(left, tops[0], first, bottoms[0])
            return overlap(moved, z2.move_left(right, tops[1], second, bottoms[1]))

        return jax.vmap(one)(first, second) / overlap(*old)

    # ``lefts[x + 1]`` and ``rights[x]`` hold the current state of the pair.
    ratios = jax.vmap(pair, (0, 0, 0, 0, 1, 1, 0))(
        lefts[:-1],
        rights[1:],
        jnp.stack([top[:-1], top[1:]], 1),
        jnp.stack([bottom[:-1], bottom[1:]], 1),
        left_site,
        right_site,
        (lefts[1:], rights[:-1]),
    )
    # ``lefts[x + 1]`` and ``rights[x]`` were divided by their norms.
    scale = jnp.exp(-forward[:-1] - backward[1:]).astype(ratios.dtype)
    return ratios.T * scale * element


@jax.tree_util.register_dataclass
@dataclass(frozen=True)
class Electrons:
    """A PEPS ready to be contracted, for pairs along the rows and along the columns.

    Args:
        rows, columns: tensors (L, L, d G, G, G, G, D / G, D / G, D / G, D / G) of zero charge.
        chi: bond dimension of the boundary MPS.
        total: charge of all electrons.
    """

    rows: jax.Array
    columns: jax.Array
    chi: int = field(metadata={"static": True})
    total: int = field(metadata={"static": True})

    @classmethod
    def build(cls, tensors, chi, total):
        """``tensors`` as from ``pack_sites``, zero outside ``used``."""
        turned = _turn(tensors, total)
        return cls(_renumber(tensors, total), _renumber(turned, total), chi, total)

    @property
    def G(self):
        return self.rows.shape[3]

    @property
    def d(self):
        """Number of states of a site."""
        return self.rows.shape[2] // self.G

    def labels(self, n):
        return string_labels(n, self.G, self.d)

    def log_amplitude(self, n):
        """Complex logarithm of the amplitude, in row-major order of the sites."""
        rows = select(self.rows, self.labels(n))
        tops, bottoms, logs = _boundaries(rows, self.chi)
        y = len(n) // 2
        *_, value, forward, _ = _environments(tops[y], rows[y], bottoms[y], self.chi)
        return complex_log(value, jnp.sum(forward) + logs[y])

    def _pass(self, n, columns, terms, derivative=False):
        """Hopping within all rows of one network, with the boundaries of that network.

        Without ``terms`` it only gives the derivatives.
        """
        amplitudes = None
        if terms is not None:
            amplitudes = terms.columns if columns else terms.rows
        tensors = self.columns if columns else self.rows
        states = self.labels(n.T if columns else n)
        rows = select(tensors, states)
        tops, bottoms, _ = _boundaries(rows, self.chi)

        def visit(inputs):
            top, sites, row, now, bottom, amplitudes = inputs
            lefts, rights, _, *logs = _environments(top, row, bottom, self.chi)
            hops = 0.0
            if amplitudes is not None:
                hops = _row_hopping(
                    top, sites, now, bottom, lefts, rights, logs, columns
                )
                hops = jnp.sum(amplitudes * hops)
            holes = None
            if derivative:
                holes = jax.vmap(z2.hole)(lefts, top, rights, bottom)
                values = overlap(holes, row, "x...,x...->x")
                holes = holes / values.reshape(-1, *(1,) * (holes.ndim - 1))
            return hops, holes

        inputs = tops, tensors, rows, states, bottoms, amplitudes
        hops, holes = jax.lax.map(visit, inputs)
        return jnp.sum(hops), holes, states

    def _stored(self, holes, states):
        """Derivatives by the stored tensors of the occupations, from those by the renumbered ones."""
        G, d, L = self.G, self.d, len(states)
        n, q = states % d, states // d
        last = jnp.zeros((L, L), int).at[-1, -1].set(self.total)
        out = q ^ jnp.asarray(charges(G, d))[n] ^ last
        up, left, right = np.indices((G, G, G))

        def one(hole, q, out):
            # The renumbering is its own inverse.
            sign = 1 - 2 * PARITY[up] * jnp.asarray(PARITY)[q]
            hole = hole[up, left ^ q, right ^ out]
            return hole * sign.astype(hole.dtype)[..., None, None, None, None]

        return jax.vmap(jax.vmap(one))(holes, q, out)

    def log_derivative(self, n):
        """``log_amplitude``, and its derivatives with respect to the stored tensors of the occupations."""
        _, holes, states = self._pass(n, False, None, derivative=True)
        return self.log_amplitude(n), self._stored(holes, states)

    def local_energy(self, n, terms):
        """Local estimator of the operator with these ``ElectronTerms``."""
        hops = self._pass(n, False, terms)[0] + self._pass(n, True, terms)[0]
        return hops + terms.diagonal(n % 4)

    def local_energies(self, states, terms):
        """``local_energy`` of many configurations (samples, 2 L**2), all down orbitals first."""
        return jax.vmap(lambda n: self.local_energy(n, terms))(occupations(states))

    def local_energy_and_derivative(self, n, terms):
        """``local_energy``, and the derivatives of ``ln(psi)`` by the stored tensors of the occupations."""
        hops, holes, states = self._pass(n, False, terms, derivative=True)
        energy = hops + self._pass(n, True, terms)[0] + terms.diagonal(n % 4)
        return energy, self._stored(holes, states)
