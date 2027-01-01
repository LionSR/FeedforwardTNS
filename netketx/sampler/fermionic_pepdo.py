"""Sweeps of the density matrix of electrons from a purified PEPS."""

from functools import partial
from typing import Any

import jax
import jax.numpy as jnp
from netket.hilbert import DoubledHilbert
from netket.sampler import MetropolisSampler
from netket.sampler.rules import LocalRule
from netket.utils import struct

from netketx._batch import map_samples
from netketx.peps import electron_density as density
from netketx.peps.boundary import (
    absorb_rows,
    cut_row,
    normalize,
    overlap,
    scan_columns,
)
from netketx.peps.electrons import _turn
from netketx.peps.fermions import configurations, occupations

from ._sweep import reset_without_amplitudes
from .thermal import ReplicaRule


def _zero_log(tensors):
    """Zero in the precision of the logarithms of norms."""
    return jnp.zeros_like(tensors, jnp.result_type(tensors.real, jnp.float32), shape=())


def _row_layers(tensors, s, t, strings):
    """Both layers of a row after moves, which leave its charge and that of the rows before as they are."""
    _, row, above = strings
    Q = density.left_charge(s ^ t)
    return jax.vmap(density.site_layers)(tensors, s, t, Q, row, above)


def _rights(top, A, B, bottom):
    """The environment beyond the last column, and the normalized ones right of every column."""
    end = density.closed(top[0])
    columns = list(zip(top, density.cut(A, B, top, bottom), bottom, strict=True))
    first, out = scan_columns(density.to_left, end, columns[1:], reverse=True)
    return end, [first, *(right for right, _ in out)]


def _redraw_row(tensors, s, t, strings, top, A, B, bottom, key, power):
    """Draw every site from its distribution given all others, from left to right.

    A draw changes ``s`` and ``t`` together: it fills or empties the orbitals that are equal in both. The
    difference of ``s`` and ``t``, and with it every charge, stays as it is. Equal states stay equal.
    """
    _, row, above = strings
    end, rights = _rights(top, A, B, bottom)
    states = jnp.arange(density.D_STATES)

    def visit(carry, column):
        left, total = carry
        site, s, t, charges, top, bottom, right, key = column

        def include(s, t):
            return density.move_right(
                left, top, *density.site_layers(site, s, t, *charges), bottom
            )

        # Unequal orbitals make some candidates the same, all equally often, which changes no probability.
        flips = states & ~(s ^ t)
        opened = jax.vmap(include)(s ^ flips, t ^ flips)
        weights = jnp.abs(jax.vmap(overlap, (0, None))(opened, right))
        new = jax.random.categorical(key, power * jnp.log(weights))
        left, lognorm = normalize(opened[new])
        flip = flips[new].astype(s.dtype)
        return (left, total + lognorm), (s ^ flip, t ^ flip, flip != 0)

    zero = _zero_log(tensors)
    tensors = cut_row(tensors, top[0].shape[-1], bottom[0].shape[-1])
    charges = list(zip(density.left_charge(s ^ t), row, above, strict=True))
    keys = jax.random.split(key, len(s))
    columns = list(zip(tensors, s, t, charges, top, bottom, rights, keys, strict=True))
    (left, total), out = scan_columns(visit, (end, zero), columns)
    log_abs = total + jnp.log(jnp.abs(overlap(left, end)))
    s, t, moved = map(jnp.stack, zip(*out, strict=True))
    return s, t, jnp.sum(moved), log_abs


def _electron_exchanges(key, old):
    """States of a pair after moves of one random spin, in ``s`` and in ``t``.

    The difference between the numbers of electrons in ``s`` and ``t`` stays as it is.
    """
    bits = jnp.arange(4, dtype=old.dtype)
    in_s, in_t = bits % 2, bits // 2
    spin = jax.random.randint(key, (), 0, 2, old.dtype)
    # Bits ``spin`` and ``spin + 2`` are the orbitals of this spin in ``s`` and in ``t``.
    others = old & ~(5 << spin)
    first, second = others[:, None] | (in_s + 4 * in_t) << spin
    difference = in_s - in_t
    old_difference = jnp.sum((old >> spin & 1) - (old >> (spin + 2) & 1))
    return first, second, difference[:, None] + difference == old_difference


def _swaps(key, old, doubled):
    """States of a pair after the two sites swap their down electrons, up electrons, or both.

    The swap can happen in ``s``, in ``t`` and in both, or only in both if not ``doubled``. It conserves the
    numbers of electrons in ``s`` and in ``t``. Equal occupations make some candidates the same, all equally
    often, which changes no probability.
    """
    layers = jnp.array([0, 1, 4, 5] if doubled else [0, 5], old.dtype)
    # Times the spins (1 to 3), these select their bits in no layer, in ``s``, in ``t``, or in both.
    flips = (old[0] ^ old[1]) & layers * jax.random.randint(key, (), 1, 4, old.dtype)
    return old[0] ^ flips, old[1] ^ flips, jnp.eye(len(flips), dtype=bool)


def _update_row_pairs(
    candidates, tensors, s, t, strings, top, A, B, bottom, key, power
):
    """Draw the states of the pairs ``(x, x + 1)`` from left to right, given those of all other sites.

    ``candidates(key, old)`` returns states ``s + 4 t`` of the first and of the second site, and which
    combinations of them are allowed. Every allowed combination conserves the charge of ``s + t`` on the pair.
    Taken as ``old`` with the same key it allows the same combinations, so the draw is reversible.
    """
    end, rights = _rights(top, A, B, bottom)
    tensors = cut_row(tensors, top[0].shape[-1], bottom[0].shape[-1])
    _, row, above = strings
    # The state of a site in both layers, and the charge of ``s + t`` on it.
    n = s + 4 * t

    def charge(n):
        return n % 4 ^ n // 4

    def site(x, n, Q):
        return density.site_layers(tensors[x], n % 4, n // 4, Q, row[x], above[x])

    def include(left, x, n, Q):
        return density.move_right(left, top[x], *site(x, n, Q), bottom[x])

    def visit(carry, inputs):
        left, n, q, moved, total = carry
        x, key = inputs
        key_candidates, key_new = jax.random.split(key)
        old = jnp.stack([n[x], n[x + 1]])
        first, second, allowed = candidates(key_candidates, old)
        behind_pair = q ^ charge(old[0]) ^ charge(old[1])

        def close(n):
            return density.move_left(
                rights[x + 1],
                top[x + 1],
                *site(x + 1, n, behind_pair ^ charge(n)),
                bottom[x + 1],
            )

        opened = jax.vmap(lambda n: include(left, x, n, q))(first)
        behind = jax.vmap(close)(second)
        elements = jax.vmap(jax.vmap(overlap, (None, 0)), (0, None))(opened, behind)
        log_abs = jnp.log(jnp.abs(elements))
        logits = jnp.where(allowed, power * log_abs, -jnp.inf)
        drawn = jax.random.categorical(key_new, logits.ravel())
        i, j = jnp.divmod(drawn, len(second))
        new = jnp.stack([first[i], second[j]])
        left, lognorm = normalize(opened[i])
        q = q ^ charge(new[0])
        n = n.at[x].set(new[0]).at[x + 1].set(new[1])
        carry = left, n, q, moved + jnp.any(new != old), total + lognorm
        return carry, total + log_abs[i, j]

    L = len(s)
    q, moved = jnp.zeros_like(n, shape=()), jnp.zeros_like(n, int, shape=())
    start = end, n, q, moved, _zero_log(tensors[0])
    steps = list(enumerate(jax.random.split(key, L - 1)))
    (_, n, _, moved, _), values = scan_columns(visit, start, steps)
    # Only behind the last pair is the environment not normalized, which gives ``ln|rho|`` of the row.
    return n % 4, n // 4, moved, values[-1]


def _update_pairs(tensors, s, t, strings, top, A, B, bottom, key, power):
    """Exchange electrons between neighbours, then draw every site. Only the exchanges count as moves."""
    key_exchange, key_draw = jax.random.split(key)
    s, t, accepted, _ = _update_row_pairs(
        *(_electron_exchanges, tensors, s, t, strings),
        *(top, A, B, bottom, key_exchange, power),
    )
    A, B = _row_layers(tensors, s, t, strings)
    s, t, _, log_abs = _redraw_row(
        tensors, s, t, strings, top, A, B, bottom, key_draw, power
    )
    return s, t, accepted, log_abs


def _sweep_rows(update, tensors, chi, s, t, key, power):
    """Update all rows from the top to the bottom. Returns the states, moves and ``ln|rho|``."""
    L = len(s)
    strings = density.string_charges(s, t)
    A, B = density.layers(tensors, s, t)

    def absorb(boundary, rows):
        return density.absorb_row(boundary, *rows, chi)

    bottoms, *_ = absorb_rows(absorb, density.upside_down(A[:0:-1], B[:0:-1]))
    rows = tensors, s, t, strings, A, B, jax.random.split(key, L)

    def take(tree, y):
        return jax.tree.map(lambda a: a[y], tree)

    def draw(top, row, bottom):
        tensors, s, t, strings, A, B, key = row
        bottom = density.from_below(bottom)
        return update(tensors, s, t, strings, top, A, B, bottom, key, power)

    def visit(carry, inputs):
        top, accepted, total = carry
        row, bottom = inputs
        tensors, _, _, strings, *_ = row
        s, t, more, _ = draw(top, row, bottom)
        top, lognorm = absorb(top, _row_layers(tensors, s, t, strings))
        return (top, accepted + more, total + lognorm), (s, t)

    # The trivial boundary has other shapes than the next ones, so the first row is outside the scan.
    trivial = density.trivial_boundary(L, A)
    start = trivial, jnp.zeros_like(s, int, shape=()), _zero_log(tensors)
    carry, first = visit(start, (take(rows, 0), take(bottoms, -1)))
    middle = take(rows, slice(1, -1)), take(bottoms, slice(-2, None, -1))
    (top, accepted, total), states = jax.lax.scan(visit, carry, middle)
    # No boundary follows the last row.
    *last, more, log_abs = draw(top, take(rows, -1), trivial)
    s, t = (
        jnp.concatenate([a[None], b, c[None]])
        for a, b, c in zip(first, states, last, strict=True)
    )
    return s, t, accepted + more, total + log_abs


class MetropolisFermionicPEPDO(MetropolisSampler):
    r"""Samples of a ``FermionicPEPDO``: pairs from :math:`|\rho(s, s')|^p`, or ``s`` from :math:`\rho(s, s)`.

    On a ``DoubledHilbert`` space a sweep draws the electrons of a random spin on every pair of neighbours,
    and then every site of ``s`` and ``s'`` together, each from its distribution given all others. The moves
    conserve the difference between the numbers of electrons in ``s`` and in ``s'``, for each spin, and the
    chains start from equal states: all other elements of the model vanish.

    With ``diagonal_of`` a sweep draws every site from its distribution given all others.

    If the space fixes the numbers of electrons of each spin, a sweep instead swaps the down electrons, the up
    electrons, or both, between neighbours: in ``s``, in ``s'`` or in both.

    Args:
        hilbert: the Hilbert space.
        sweep_size: number of passes over the lattice.
        chi: bond dimension of the boundaries, by default that of the model. The samples follow the elements
            of this truncation.
        diagonal_of: the model whose diagonal is sampled.
    """

    chi: int | None = struct.field(pytree_node=False, default=None)
    diagonal_of: Any = struct.field(pytree_node=False, default=None)

    def __init__(self, hilbert, *, sweep_size=1, chi=None, diagonal_of=None, **kwargs):
        self.chi = chi
        self.diagonal_of = diagonal_of
        physical = getattr(hilbert, "physical", hilbert)
        if hilbert.constrained and None in (physical.n_fermions_per_spin or (None,)):
            raise ValueError("Fix the number of electrons of each spin, or none.")
        # The rule only draws the first states: equal ones of a pair.
        rule = LocalRule()
        if isinstance(hilbert, DoubledHilbert):
            if diagonal_of is not None:
                raise ValueError("The diagonal has the states of the physical space.")
            rule = ReplicaRule(rule)
        elif diagonal_of is None:
            raise ValueError("Give the model whose diagonal is sampled.")
        elif kwargs.setdefault("machine_pow", 1) != 1:
            raise ValueError("The diagonal is sampled with machine_pow=1.")
        super().__init__(hilbert, rule, sweep_size=sweep_size, **kwargs)

    _reset = reset_without_amplitudes

    def diagonal(self, model):
        """The sampler of the diagonal of ``model`` that belongs to this sampler of its pairs."""
        return type(self)(
            self.hilbert.physical,
            sweep_size=self.sweep_size,
            chi=self.chi,
            diagonal_of=model,
            n_chains=self.n_chains,
            reset_chains=self.reset_chains,
            chunk_size=self.chunk_size,
            dtype=self.dtype,
        )

    def _sample_next(self, machine, parameters, state):
        doubled = self.diagonal_of is None
        model = machine if doubled else self.diagonal_of
        tensors = model.apply(parameters, method=model.contracted_tensors)
        chi = self.chi or model.chi
        rng, key = jax.random.split(state.rng)
        s, t = jnp.split(state.σ, 2, axis=-1) if doubled else (state.σ, state.σ)
        s, t = occupations(s), occupations(t)
        L = s.shape[-1]
        fixed = self.hilbert.constrained
        pairs = doubled or fixed
        if fixed:
            update = partial(_update_row_pairs, partial(_swaps, doubled=doubled))
        else:
            update = _update_pairs if doubled else _redraw_row
        # Pairs are neighbours in a row, so those of the columns need the reflected lattice.
        networks = (tensors, _turn(tensors, 0)) if pairs else (tensors,)

        def chain(networks, s, t, key):
            def once(carry, key):
                s, t, accepted, _ = carry
                for k, tensors in enumerate(networks):
                    # The second network is that of the lattice reflected about its diagonal.
                    s, t = (s.T, t.T) if k else (s, t)
                    s, t, more, log_abs = _sweep_rows(
                        update,
                        *(tensors, chi, s, t),
                        *(jax.random.fold_in(key, k), self.machine_pow),
                    )
                    s, t = (s.T, t.T) if k else (s, t)
                    accepted = accepted + more
                return (s, t, accepted, log_abs), None

            zeros = (
                jnp.zeros_like(s, int, shape=()),
                _zero_log(networks[0]),
            )
            keys = jax.random.split(key, self.sweep_size)
            return jax.lax.scan(once, (s, t, *zeros), keys)[0]

        run = map_samples(chain, (False, True, True, True), self.chunk_size)
        s, t, accepted, log_abs = run(networks, s, t, jax.random.split(key, len(s)))
        parts = (s, t) if doubled else (s,)
        σ = jnp.concatenate([configurations(n) for n in parts], axis=1)
        σ = σ.reshape(state.σ.shape).astype(state.σ.dtype)
        proposed = 2 * L * (L - 1) if pairs else L * L
        state = state.replace(
            σ=σ,
            log_prob=(self.machine_pow * log_abs).astype(state.log_prob.dtype),
            rng=rng,
            n_accepted_proc=state.n_accepted_proc + accepted,
            n_steps_proc=state.n_steps_proc
            + proposed * self.sweep_size * self.n_batches,
        )
        return state, (state.σ, state.log_prob)
