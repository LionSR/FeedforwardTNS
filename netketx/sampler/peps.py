"""Metropolis sweeps of an open PEPS that reuse its boundary environments."""

from typing import Any

import jax
import jax.numpy as jnp
from netket.hilbert import DoubledHilbert
from netket.jax.sharding import shard_along_axis
from netket.sampler import MetropolisSampler
from netket.sampler.rules import LocalRule
from netket.utils import struct

from netketx._batch import map_samples
from netketx.models.utils import local_indices, local_indices_mixed
from netketx.peps.boundary import absorb_rows, normalize, overlap, scan_columns
from netketx.peps.network import Ket

from ._sweep import reset_without_amplitudes
from .thermal import ReplicaRule


def _propose(move, key, states, x, sizes):
    """Symmetric proposal at column ``x``. Returns the new states of ``x`` and of its right neighbour.

    A state ``u * sizes[1] + v`` has two labels: the row and the column state of a density matrix, or the
    physical and the Kraus state of a purification. ``sizes[1]`` is 1 for a ket.
    """
    partner = min(x + 1, len(states) - 1)
    (u, v), (other_u, other_v) = (jnp.divmod(states[i], sizes[1]) for i in (x, partner))
    if move == "exchange":
        # Exchange the first labels, the second ones, or both.
        which = jax.random.randint(key, (), 0, 3 if sizes[1] > 1 else 1)
        swap_u, swap_v = which != 1, which != 0
        new = jnp.where(swap_u, other_u, u), jnp.where(swap_v, other_v, v)
        other = jnp.where(swap_u, u, other_u), jnp.where(swap_v, v, other_v)
        return tuple(a * sizes[1] + b for a, b in (new, other))
    if move == "redraw":
        size = sizes[0] * sizes[1]
        shift = jax.random.randint(key, (), 1, size, states.dtype)
        return (states[x] + shift) % size, states[partner]
    if move == "redraw second":
        shift = jax.random.randint(key, (), 1, sizes[1], states.dtype)
        return u * sizes[1] + (v + shift) % sizes[1], states[partner]
    raise ValueError(f"Unknown move {move!r}.")


def _update_row(network, y, states, top, bottom, key, move, sizes, power):
    """One pass over row ``y``. Everything right of the current column still has its old states.

    Args:
        network: a ``Ket`` or a ``Density``.
        states: (L,) state of every site of the row.
        top, bottom: boundaries above and below the row.
        move, sizes: see ``_propose``.
        power: the rows are sampled from ``|amplitude| ** power``.

    Returns:
        The new states, the number of accepted moves, the environments left of every column, and the
        logarithm of the absolute value of the closed row.
    """
    L = len(states)
    columns = list(range(L))
    pairs = move == "exchange"

    def to_left(right, x):
        new = network.move_left(right, top[x], y, x, states[x], bottom[x])
        new, lognorm = normalize(new)
        return new, (right, lognorm)

    _, out = scan_columns(to_left, network.closed(), columns, reverse=True)
    rights, lognorms = zip(*out, strict=True)

    def visit(carry, inputs):
        left, states, accepted, total = carry
        before = left
        x, key = inputs
        key_move, key_accept = jax.random.split(key)

        old = states[x]
        new, new_partner = _propose(move, key_move, states, x, sizes)
        changed = states.at[x].set(new)
        differs = new != old
        behind, scale = rights[x], 1
        if pairs and x == L - 1:
            # The last column has no right neighbour.
            differs = jnp.zeros_like(differs)
        elif pairs:
            partner = x + 1
            differs = differs | (new_partner != states[partner])
            changed = changed.at[partner].set(new_partner)
            behind = network.move_left(
                rights[partner], top[partner], y, partner, new_partner, bottom[partner]
            )
            scale = jnp.exp(-lognorms[partner])
        with_old, with_new = network.move_right(
            left, top[x], y, x, jnp.stack([old, new]), bottom[x]
        )
        ratio = overlap(with_new, behind) / overlap(with_old, rights[x]) * scale
        accept = differs & (jax.random.uniform(key_accept) < jnp.abs(ratio) ** power)
        left = jnp.where(accept, with_new, with_old)
        states = jnp.where(accept, changed, states)
        left, lognorm = normalize(left)
        return (left, states, accepted + accept, total + lognorm), before

    accepted = jnp.zeros_like(states, int, shape=())
    start = (network.closed(), states, accepted, jnp.zeros_like(lognorms[0]))
    (_, states, accepted, total), lefts = scan_columns(
        visit, start, list(zip(columns, jax.random.split(key, L), strict=True))
    )
    return states, accepted, lefts, total


def sweep_rows(network, states, key, move, sizes, power=2):
    """Update all rows from the top to the bottom.

    Returns:
        The states, the number of accepted moves, and the logarithm of the absolute value of the
        amplitude of the new states.
    """
    L = len(states)
    keys = jax.random.split(key, L)

    def from_below(boundary, row):
        new = network.absorb(boundary, *row, from_below=True)
        return new, None

    rows = jnp.arange(L), states
    below = jax.tree.map(lambda a: a[:0:-1], rows)
    bottoms, *_ = absorb_rows(from_below, below)

    def update(y, top, bottom):
        return _update_row(
            network, y, states[y], top, bottom, keys[y], move, sizes, power
        )

    def visit(top, y, above):
        """Update a row and add it to the boundary ``above``, which is None for the first row."""
        bottom = jax.tree.map(lambda a: a[L - 2 - y], bottoms)
        new, accepted, lefts, _ = update(y, top, bottom)
        top, lognorm = network.absorb_above(above, y, new, lefts)
        return top, (new, accepted, lognorm)

    trivial = network.boundary()
    top, first = visit(trivial, 0, None)
    top, between = jax.lax.scan(
        lambda top, y: visit(top, y, top), top, jnp.arange(1, L - 1)
    )
    last, more, _, lognorm = update(L - 1, top, trivial)
    updated, accepted, lognorms = jax.tree.map(
        lambda a, b, c: jnp.concatenate([a[None], b, c[None]]),
        first,
        between,
        (last, more, lognorm),
    )
    return updated, jnp.sum(accepted), jnp.sum(lognorms)


def sweep(network, states, key, moves, sizes, power=2):
    """For every move one pass over the rows and one over the columns, that is over every pair.

    Args:
        network: a ``Ket`` or a ``Density``.
        states: (L, L) states of one configuration.
        moves: names of the proposals, see ``_propose``.
        sizes: sizes of the two labels of a state.
        power: sample from ``|amplitude| ** power``. Below 2, configurations near a node of the state are
            visited more often, and averages need the weights ``|amplitude| ** (2 - power)``.

    Returns:
        See ``sweep_rows``.
    """
    accepted = 0
    for move, subkey in zip(moves, jax.random.split(key, len(moves)), strict=True):
        key_rows, key_columns = jax.random.split(subkey)
        states, some, _ = sweep_rows(network, states, key_rows, move, sizes, power)
        states, more, log_abs = sweep_rows(
            network.reflected(), states.T, key_columns, move, sizes, power
        )
        states, accepted = states.T, accepted + some + more
    return states, accepted, log_abs


class _Purification(LocalRule):
    """Keeps the Kraus labels of the chains in the state of the sampler.

    They are stored relative to the physical labels. The chains start from equal labels, as in the
    purification of the identity, because the amplitude of random labels can vanish.
    """

    def init_state(self, sampler, machine, parameters, key):
        return shard_along_axis(
            jnp.zeros((sampler.n_batches, sampler.hilbert.size), jnp.int32), axis=0
        )


class MetropolisPEPS(MetropolisSampler):
    r"""Metropolis sampler of :math:`|\psi|^p` for the open PEPS models of ``netketx``.

    The power is ``machine_pow``, 2 by default. On a ``DoubledHilbert`` space it draws the pairs
    :math:`(s, s')` of a PEPDO from :math:`|\rho(s, s')|^p`, with the boundaries of the two layers.
    With ``diagonal_of`` it draws the states :math:`s` of a PEPDO from :math:`\rho(s, s)`.

    A sweep visits the pairs of neighbours, or the sites, in a fixed order. The environments of a pair
    follow from those of the pair before it, so a move costs a few small contractions instead of a
    whole network. ``sweep_size`` counts passes over the lattice; each proposes every horizontal and
    every vertical pair once, or every site twice.

    The acceptance ratios carry the truncation error of the environments, as any truncated amplitude
    does. It decreases with the bond dimension ``chi`` of the boundaries.

    Args:
        hilbert: the Hilbert space.
        exchange: exchange neighbours, which conserves the magnetization, or redraw single sites. A pair
            exchanges the neighbours of ``s``, of ``s'`` or of both, and with ``exchange=False`` it does
            so as well: a redrawn site alone cannot move ``s`` against ``s'`` if ``rho`` conserves the
            magnetization.
            Exchanges alone leave the magnetization of every chain at its first value. To sample all
            sectors, as for a thermal state, use ``exchange=False``.
        chi: bond dimension of the boundaries, by default that of the model. The samples follow the
            amplitudes truncated to ``chi``. Twice the bond dimension of the PEPS is enough for the
            ratios: reweighted from ``chi = 16`` to 24, samples of doped Hubbard electrons on 8x8 sites
            with ``D = 8`` keep 99.8 % of their effective number, but almost none from ``chi = 8``.
            Give the model a larger ``chi``, because outliers dominate energies at that of the sampler.
        diagonal_of: the model of a density matrix, whose diagonal is sampled. The chains draw the physical and
            the Kraus labels from the square of the purification, a network of one layer, and the samples
            leave out the Kraus labels. ``log_prob`` belongs to both. The default ``chi`` is ``2 * D``.
        chunk_size: number of chains per device that move at once. The one of the ``MCState`` does not reach
            the sampler.
    """

    exchange: bool = struct.field(pytree_node=False, default=True)
    chi: int | None = struct.field(pytree_node=False, default=None)
    diagonal_of: Any = struct.field(pytree_node=False, default=None)

    def __init__(
        self,
        hilbert,
        *,
        exchange=True,
        sweep_size=1,
        chi=None,
        diagonal_of=None,
        **kwargs,
    ):
        self.exchange = exchange
        self.chi = chi
        self.diagonal_of = diagonal_of
        rule = LocalRule()
        if diagonal_of is not None:
            if isinstance(hilbert, DoubledHilbert):
                raise ValueError("The diagonal has the states of the physical space.")
            if kwargs.setdefault("machine_pow", 1) != 1:
                raise ValueError("The diagonal is sampled with machine_pow=1.")
            rule = _Purification()
        elif isinstance(hilbert, DoubledHilbert):
            # It only draws the first states: equal s and s', where rho is positive.
            rule = ReplicaRule(rule)
        super().__init__(hilbert, rule, sweep_size=sweep_size, **kwargs)

    _reset = reset_without_amplitudes

    def diagonal(self, model):
        """The sampler of the diagonal of ``model`` that belongs to this sampler of its pairs."""
        return type(self)(
            self.hilbert.physical,
            exchange=self.exchange,
            sweep_size=self.sweep_size,
            diagonal_of=model,
            n_chains=self.n_chains,
            reset_chains=self.reset_chains,
            chunk_size=self.chunk_size,
            dtype=self.dtype,
        )

    def _network(self, machine, parameters):
        """The network, and the sizes of the two labels of its states."""
        d = self.hilbert.local_size
        if self.diagonal_of is not None:
            model = self.diagonal_of
            tensors = model.apply(parameters, method=model.contracted_tensors)
            D, K = tensors.shape[-2:]
            tensors = jnp.moveaxis(tensors, -1, 3)
            tensors = tensors.reshape(*tensors.shape[:2], d * K, *tensors.shape[4:])
            return Ket.build(tensors, self.chi or 2 * D), (d, K)
        network = machine.apply(parameters, method=machine.network)
        if self.chi is not None:
            network = network.truncated(self.chi)
        return network, (d, d if isinstance(self.hilbert, DoubledHilbert) else 1)

    def _moves(self, sizes):
        if sizes[1] == 1:
            return ("exchange",) if self.exchange else ("redraw",)
        if not self.exchange:
            return "exchange", "redraw"
        if self.diagonal_of is not None:
            # Nothing conserves the Kraus labels in general.
            return "exchange", "redraw second"
        return ("exchange",)

    def _sample_next(self, machine, parameters, state):
        network, sizes = self._network(machine, parameters)
        moves = self._moves(sizes)
        L, second = network.tensors.shape[0], sizes[1]
        doubled = isinstance(self.hilbert, DoubledHilbert)
        rng, key = jax.random.split(state.rng)
        if doubled:
            physical = self.hilbert.physical
            row, column, _ = local_indices_mixed(physical, state.σ)
            qn = row.astype(jnp.int32) * second + column
        else:
            qn = local_indices(self.hilbert, state.σ)[0].astype(jnp.int32)
        if self.diagonal_of is not None:
            qn = qn * second + (qn + state.rule_state) % second

        # The sum over the Kraus labels of |psi|^2 is the diagonal itself.
        power = self.machine_pow if self.diagonal_of is None else 2

        def chain(network, qn, key):
            def once(_, carry):
                qn, key, accepted, _ = carry
                key, now = jax.random.split(key)
                qn, more, log_abs = sweep(network, qn, now, moves, sizes, power)
                return qn, key, accepted + more, log_abs

            real = jnp.result_type(network.tensors.real, jnp.float32)
            zero = jnp.zeros_like(network.tensors, real, shape=())
            start = qn, key, jnp.zeros_like(qn, int, shape=()), zero
            return jax.lax.fori_loop(0, self.sweep_size, once, start)

        qn, _, accepted, log_abs = map_samples(
            chain, (False, True, True), self.chunk_size
        )(network, qn.reshape(-1, L, L), jax.random.split(key, len(qn)))
        qn = qn.reshape(-1, L * L)
        if doubled:
            parts = jnp.divmod(qn, second)
            σ = jnp.concatenate(
                [
                    physical.local_indices_to_states(part, dtype=state.σ.dtype)
                    for part in parts
                ],
                axis=-1,
            )
        else:
            qn, kraus = jnp.divmod(qn, second)
            σ = self.hilbert.local_indices_to_states(qn, dtype=state.σ.dtype)
            if self.diagonal_of is not None:
                state = state.replace(rule_state=(kraus - qn) % second)
        proposed = 2 * sum(
            L * (L - 1) if move == "exchange" else L * L for move in moves
        )
        state = state.replace(
            σ=σ,
            log_prob=(power * log_abs).astype(state.log_prob.dtype),
            rng=rng,
            n_accepted_proc=state.n_accepted_proc + accepted,
            n_steps_proc=state.n_steps_proc
            + self.sweep_size * self.n_batches * proposed,
        )
        return state, (state.σ, state.log_prob)
