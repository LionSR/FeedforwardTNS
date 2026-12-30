"""Metropolis sweeps of a fermionic PEPS at a fixed number of electrons per spin."""

from dataclasses import replace

import jax
import jax.numpy as jnp
import numpy as np
from netket.sampler import MetropolisSampler
from netket.sampler.rules import LocalRule
from netket.utils import struct

from netketx._batch import map_samples
from netketx.peps import z2
from netketx.peps.boundary import normalize, overlap
from netketx.peps.fermions import charges

from ._sweep import reset_without_amplitudes


def _exchanges():
    """For the bits (electron, ancilla, electron, ancilla) of one spin on a pair: twelve targets (16, 12).

    Electrons minus ancillas are conserved, and every pattern with the same difference is equally likely.
    """
    bits = np.arange(16)[:, None] >> np.arange(4) & 1
    difference = bits @ [1, -1, 1, -1]
    patterns = [np.flatnonzero(difference == value) for value in difference]
    return np.stack([np.resize(p, 12) for p in patterns])


EXCHANGES = _exchanges()


def _propose(key, first, second, d):
    """New states of a pair. The proposal is symmetric and conserves the charge of the pair."""
    if d == 4:
        flip = (first ^ second) & jax.random.randint(key, (), 1, 4, first.dtype)
        return first ^ flip, second ^ flip
    key, key_target = jax.random.split(key)
    which = jax.random.randint(key, (), 1, 4, first.dtype)
    targets = jax.random.randint(key_target, (2,), 0, 12)
    new = first, second
    for spin in range(2):
        places = (first, spin), (first, spin + 2), (second, spin), (second, spin + 2)
        old = sum((state >> bit & 1) << k for k, (state, bit) in enumerate(places))
        change = old ^ jnp.asarray(EXCHANGES, first.dtype)[old, targets[spin]]
        change = change * (which >> spin & 1)
        new = tuple(
            state ^ ((part & 1) << spin | (part >> 1 & 1) << (spin + 2))
            for state, part in zip(new, (change, change >> 2), strict=True)
        )
    return new


def _update_row(tensors, states, top, bottom, key, power, step=1):
    """Move down electrons, up electrons, or both, on the pairs ``(x, x + step)`` of a row from left to right.

    Everything right of the current column still has its old states.

    Returns:
        The new states, the number of accepted moves, the environments left of every column, and the
        logarithm of the absolute value of the closed row.
    """
    L = len(states)
    G = top.shape[1]
    d = tensors.shape[1] // G
    charge = jnp.asarray(charges(G, d))
    closed = z2.end(G * top.shape[3], G * top.shape[5], G, top)

    def to_left(right, column):
        new, lognorm = normalize(z2.move_left(right, *column))
        return new, (right, lognorm)

    columns = top, tensors[jnp.arange(L), states], bottom
    _, (rights, lognorms) = jax.lax.scan(to_left, closed, columns, reverse=True)

    def visit(carry, inputs):
        left, states, accepted, total = carry
        x, key = inputs
        key_move, key_accept = jax.random.split(key)
        places = x + jnp.arange(step + 1)
        inside = places[-1] < L
        places = jnp.minimum(places, L - 1)
        old = states[places]
        n, q = old % d, old[0] // d
        new, partner = _propose(key_move, n[0], n[-1], d)
        moves = inside & ((new != n[0]) | (partner != n[-1]))
        moved = n.at[0].set(new).at[-1].set(partner)
        # The label of a site contains the charge of the sites on its left.
        for k in range(step + 1):
            moved = moved.at[k].add(d * q)
            q = q ^ charge[moved[k] % d]
        sites = tensors[x, jnp.stack([old[0], moved[0]])]
        with_old, with_new = jax.vmap(
            lambda site: z2.move_right(left, top[x], site, bottom[x])
        )(sites)
        behind, scale = rights[places[-1]], 0.0
        for k in range(step, 0, -1):
            at = places[k]
            behind = z2.move_left(behind, top[at], tensors[at, moved[k]], bottom[at])
            scale = scale + lognorms[at]
        before_move = jnp.abs(overlap(with_old, rights[x]))
        after_move = jnp.abs(overlap(with_new, behind)) * jnp.exp(-scale)
        # No division: a chain leaves a configuration of amplitude zero at the first possible move.
        bound = jax.random.uniform(key_accept) ** (1 / power)
        accept = moves & (bound * before_move < after_move)
        changed = states.at[places].set(moved)
        states = jnp.where(accept, changed, states)
        after, lognorm = normalize(jnp.where(accept, with_new, with_old))
        return (after, states, accepted + accept, total + lognorm), left

    zero = jnp.zeros_like(states, int, shape=())
    start = closed, states, zero, jnp.zeros_like(lognorms[0])
    (left, states, accepted, total), lefts = jax.lax.scan(
        visit, start, (jnp.arange(L - 1), jax.random.split(key, L - 1))
    )
    value = overlap(
        z2.move_right(left, top[-1], tensors[-1, states[-1]], bottom[-1]), closed
    )
    lefts = jnp.concatenate([lefts, left[None]])
    return states, accepted, lefts, total + jnp.log(jnp.abs(value))


def _sweep_rows(tensors, chi, states, key, power, step=1):
    """Update all rows from the top to the bottom. Returns the states, moves, and ``ln|psi|``."""
    L, G, D = len(states), tensors.shape[3], tensors.shape[3] * tensors.shape[-1]

    def from_below(boundary, row):
        upside_down = z2.permute(row, "ulrd->dlru")
        return z2.absorb_row(boundary, upside_down)[0], boundary

    y, x = jnp.indices(states.shape)
    start = z2.trivial_boundary(L, chi, D, G, tensors)
    rows = tensors[y, x, states]
    bottom, bottoms = jax.lax.scan(from_below, start, rows[1:], reverse=True)
    bottoms = jnp.concatenate([bottom[None], bottoms])

    def visit(top, row):
        tensors, old, bottom, key = row
        new, accepted, lefts, _ = _update_row(
            tensors, old, top, bottom, key, power, step
        )
        top, lognorm = z2.absorb_above(top, tensors[jnp.arange(L), new], lefts)
        return top, (new, accepted, lognorm)

    rows = tensors, states, bottoms, jax.random.split(key, L)
    before = jax.tree.map(lambda a: a[:-1], rows)
    last = jax.tree.map(lambda a: a[-1], rows)
    top, (states, accepted, lognorms) = jax.lax.scan(visit, start, before)
    new, more, _, value = _update_row(last[0], last[1], top, *last[2:], power, step)
    states = jnp.concatenate([states, new[None]])
    return states, jnp.sum(accepted) + more, jnp.sum(lognorms) + value


def sweep_electrons(network, n, key, power=2, second=False):
    """One pass over the horizontal pairs and one over the vertical ones.

    ``second`` adds a pass over the pairs ``(y, y + 2)`` of the columns. A Hamiltonian that moves electrons
    only by two sites along ``y`` keeps the number of electrons in every second row, and the moves between
    neighbours alone would then never move an electron to another row.
    """
    accepted = 0
    first, last = jax.random.split(key)
    passes = [(False, 1, first), (True, 1, last)]
    if second:
        passes.append((True, 2, jax.random.fold_in(key, 2)))
    for turned, step, key in passes:
        tensors = network.columns if turned else network.rows
        states = network.labels(n.T if turned else n)
        states, some, log_abs = _sweep_rows(
            tensors, network.chi, states, key, power, step
        )
        n, accepted = states % network.d, accepted + some
        n = n.T if turned else n
    return n, accepted, log_abs


class MetropolisFermionicPEPS(MetropolisSampler):
    """Sweeps of a ``FermionicPEPS``: neighbours exchange their down electrons, up electrons, or both.

    Args:
        sweep_size: number of passes over all pairs of the lattice.
        chi: bond dimension of the boundaries, by default that of the model. The samples follow the
            amplitudes of this truncation.
    """

    chi: int | None = struct.field(pytree_node=False, default=None)

    def __init__(self, hilbert, *, sweep_size=1, chi=None, **kwargs):
        self.chi = chi
        # The rule only draws the first states.
        super().__init__(hilbert, LocalRule(), sweep_size=sweep_size, **kwargs)

    _reset = reset_without_amplitudes

    def _sample_next(self, machine, parameters, state):
        network = machine.apply(parameters, method=machine.network)
        if self.chi is not None:
            network = replace(network, chi=self.chi)
        rng, key = jax.random.split(state.rng)
        n = machine.labels(state.σ)
        L = n.shape[-1]

        def chain(network, n, key):
            def once(carry, key):
                n, accepted, _ = carry
                n, more, log_abs = sweep_electrons(network, n, key, self.machine_pow)
                return (n, accepted + more, log_abs), None

            real = jnp.result_type(network.rows.real, jnp.float32)
            zero = jnp.zeros_like(network.rows, real, shape=())
            start = n, jnp.zeros_like(n, int, shape=()), zero
            return jax.lax.scan(once, start, jax.random.split(key, self.sweep_size))[0]

        run = map_samples(chain, (False, True, True), self.chunk_size)
        n, accepted, log_abs = run(network, n, jax.random.split(key, len(n)))
        σ = jnp.stack([n % 2, n // 2], axis=1).reshape(state.σ.shape)
        proposed = 2 * L * (L - 1) * self.sweep_size * self.n_batches
        state = state.replace(
            σ=σ.astype(state.σ.dtype),
            log_prob=(self.machine_pow * log_abs).astype(state.log_prob.dtype),
            rng=rng,
            n_accepted_proc=state.n_accepted_proc + accepted,
            n_steps_proc=state.n_steps_proc + proposed,
        )
        return state, (state.σ, state.log_prob)
