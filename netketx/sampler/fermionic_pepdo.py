"""Sweeps of the density matrix of electrons from a purified PEPS."""

from typing import Any

import jax
import jax.numpy as jnp
from netket.hilbert import DoubledHilbert
from netket.sampler import MetropolisSampler
from netket.sampler.rules import LocalRule
from netket.utils import struct

from netketx._batch import map_samples
from netketx.peps import electron_density as density
from netketx.peps.boundary import normalize, overlap
from netketx.peps.electrons import _turn
from netketx.peps.fermions import configurations, occupations

from ._sweep import reset_without_amplitudes
from .fermionic_peps import _propose
from .thermal import ReplicaRule


def _rights(top, A, B, bottom):
    """Normalized environments right of every column, and the logarithms of their norms."""
    end = density.closed(density.G * top.shape[4], A.shape[-2], A)

    def to_left(right, column):
        new, lognorm = normalize(density.move_left(right, *column))
        return new, (right, lognorm)

    _, found = jax.lax.scan(to_left, end, (top, A, B, bottom), reverse=True)
    return end, *found


def _redraw_row(tensors, s, t, strings, top, A, B, bottom, key, power):
    """Draw every site of the diagonal from its distribution given all others, from left to right.

    It has the arguments of ``_exchange_row``. Equal states need neither ``t`` nor ``strings``.
    """
    end, rights, _ = _rights(top, A, B, bottom)
    states = jnp.arange(density.D_STATES)

    def visit(carry, column):
        left, total = carry
        site, old, top, bottom, right, key = column

        def include(n):
            return density.move_right(
                left, top, *density.site_layers(site, n, n, 0, 0, 0), bottom
            )

        opened = jax.vmap(include)(states)
        weights = jnp.abs(jax.vmap(overlap, (0, None))(opened, right))
        new = jax.random.categorical(key, power * jnp.log(weights))
        left, lognorm = normalize(opened[new])
        return (left, total + lognorm), (new.astype(old.dtype), new != old)

    zero = jnp.zeros_like(tensors.real, shape=())
    columns = tensors, s, top, bottom, rights, jax.random.split(key, len(s))
    (left, total), (new, moved) = jax.lax.scan(visit, (end, zero), columns)
    log_abs = total + jnp.log(jnp.abs(overlap(left, end)))
    return new, new, jnp.sum(moved), log_abs


def _exchange_row(tensors, s, t, strings, top, A, B, bottom, key, power):
    """Metropolis moves of the pairs ``(x, x + 1)``, which conserve the difference of ``s`` and ``t``."""
    end, rights, lognorms = _rights(top, A, B, bottom)
    _, row, above = strings
    # ``_propose`` takes ``t`` for the ancilla and conserves the difference of ``s`` and ``t``.
    n = s + 4 * t

    def site(x, n, Q):
        return density.site_layers(tensors[x], n % 4, n // 4, Q, row[x], above[x])

    def include(left, x, n, Q):
        return density.move_right(left, top[x], *site(x, n, Q), bottom[x])

    def visit(carry, inputs):
        left, n, q, accepted, total = carry
        x, key = inputs
        key_move, key_accept = jax.random.split(key)
        old = n[x], n[x + 1]
        new = _propose(key_move, *old, 16)
        moves = (new[0] != old[0]) | (new[1] != old[1])
        with_old, with_new = jax.vmap(lambda n: include(left, x, n, q))(
            jnp.stack([old[0], new[0]])
        )
        after = q ^ new[0] % 4 ^ new[0] // 4
        behind = density.move_left(
            rights[x + 1], top[x + 1], *site(x + 1, new[1], after), bottom[x + 1]
        )
        ratio = overlap(with_new, behind) / overlap(with_old, rights[x])
        ratio = ratio * jnp.exp(-lognorms[x + 1]).astype(ratio.dtype)
        accept = moves & (jax.random.uniform(key_accept) < jnp.abs(ratio) ** power)
        n = jnp.where(accept, n.at[x].set(new[0]).at[x + 1].set(new[1]), n)
        left, lognorm = normalize(jnp.where(accept, with_new, with_old))
        # The charge of ``s + t`` to the left of the next site.
        q = q ^ n[x] % 4 ^ n[x] // 4
        return (left, n, q, accepted + accept, total + lognorm), None

    L = len(s)
    q, accepted = jnp.zeros_like(n, shape=()), jnp.zeros_like(n, int, shape=())
    start = end, n, q, accepted, jnp.zeros_like(lognorms[0])
    steps = jnp.arange(L - 1), jax.random.split(key, L - 1)
    (left, n, q, accepted, total), _ = jax.lax.scan(visit, start, steps)
    last = include(left, L - 1, n[-1], q)
    return n % 4, n // 4, accepted, total + jnp.log(jnp.abs(overlap(last, end)))


def _sweep_rows(update, tensors, chi, s, t, key, power):
    """Update all rows from the top to the bottom. Returns the states, moves and ``ln|rho|``."""
    L = len(s)
    strings = density.string_charges(s, t)
    A, B = density.layers(tensors, s, t)
    start = density.trivial_boundary(L, chi, A.shape[-2], A)

    def from_below(boundary, rows):
        return density.absorb_row(boundary, *rows)[0], boundary

    flipped = density.upside_down(A[1:], B[1:])
    first, rest = jax.lax.scan(from_below, start, flipped, reverse=True)
    bottoms = density.from_below(jnp.concatenate([first[None], rest]))

    def visit(carry, inputs):
        top, accepted, total = carry
        tensors, s, t, strings, A, B, bottom, key = inputs
        s, t, more, _ = update(tensors, s, t, strings, top, A, B, bottom, key, power)
        # The moves leave the charges of the row and of the rows before as they are.
        _, row, above = strings
        A, B = jax.vmap(density.site_layers)(
            tensors, s, t, density.left_charge(s ^ t), row, above
        )
        top, lognorm = density.absorb_row(top, A, B)
        return (top, accepted + more, total + lognorm), (s, t)

    rows = tensors, s, t, strings, A, B, bottoms, jax.random.split(key, L)
    before = jax.tree.map(lambda a: a[:-1], rows)
    zeros = jnp.zeros_like(s, int, shape=()), jnp.zeros_like(tensors.real, shape=())
    (top, accepted, total), states = jax.lax.scan(visit, (start, *zeros), before)
    # No boundary follows the last row.
    *last, A, B, bottom, key = jax.tree.map(lambda a: a[-1], rows)
    *new, more, log_abs = update(*last, top, A, B, bottom, key, power)
    s, t = (jnp.concatenate([a, b[None]]) for a, b in zip(states, new, strict=True))
    return s, t, accepted + more, total + log_abs


class MetropolisFermionicPEPDO(MetropolisSampler):
    r"""Samples of a ``FermionicPEPDO``: pairs from :math:`|\rho(s, s')|^p`, or ``s`` from :math:`\rho(s, s)`.

    On a ``DoubledHilbert`` space a sweep proposes to change ``s``, ``s'`` or both on every pair of
    neighbours. The moves conserve the difference between the numbers of electrons in ``s`` and in ``s'``,
    for each spin, and the chains start from equal states. The samples thus belong to
    :math:`\sum_N P_N \rho P_N`, with the projectors on the numbers of electrons. It is a density matrix
    with the same mean of every operator that conserves these numbers.

    With ``diagonal_of`` a sweep draws every site from its distribution given all others.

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
        networks = (tensors, _turn(tensors, 0)) if doubled else (tensors,)

        def chain(networks, s, t, key):
            def once(carry, key):
                s, t, accepted, _ = carry
                for k, tensors in enumerate(networks):
                    # The second network is that of the lattice reflected about its diagonal.
                    s, t = (s.T, t.T) if k else (s, t)
                    s, t, more, log_abs = _sweep_rows(
                        _exchange_row if doubled else _redraw_row,
                        *(tensors, chi, s, t),
                        *(jax.random.fold_in(key, k), self.machine_pow),
                    )
                    s, t = (s.T, t.T) if k else (s, t)
                    accepted = accepted + more
                return (s, t, accepted, log_abs), None

            zeros = (
                jnp.zeros_like(s, int, shape=()),
                jnp.zeros_like(networks[0].real, shape=()),
            )
            keys = jax.random.split(key, self.sweep_size)
            return jax.lax.scan(once, (s, t, *zeros), keys)[0]

        run = map_samples(chain, (False, True, True, True), self.chunk_size)
        s, t, accepted, log_abs = run(networks, s, t, jax.random.split(key, len(s)))
        parts = (s, t) if doubled else (s,)
        σ = jnp.concatenate([configurations(n) for n in parts], axis=1)
        σ = σ.reshape(state.σ.shape).astype(state.σ.dtype)
        proposed = 2 * L * (L - 1) if doubled else L * L
        state = state.replace(
            σ=σ,
            log_prob=(self.machine_pow * log_abs).astype(state.log_prob.dtype),
            rng=rng,
            n_accepted_proc=state.n_accepted_proc + accepted,
            n_steps_proc=state.n_steps_proc
            + proposed * self.sweep_size * self.n_batches,
        )
        return state, (state.σ, state.log_prob)
