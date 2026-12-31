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
from netketx.peps.kernels.einsum import unit_scale
from netketx.peps.network import Ket

from ._sweep import reset_without_amplitudes
from .thermal import ReplicaRule


def _exchanged(old, sizes, conserved):
    """Which states (n, n) of two sites keep or exchange the first ``conserved`` labels of ``old``."""
    labels = jnp.divmod(jnp.arange(sizes[0] * sizes[1]), sizes[1])
    allowed = True
    for of, first, second in zip(
        labels[:conserved],
        *(jnp.divmod(a, sizes[1])[:conserved] for a in old),
        strict=True,
    ):
        a, b = of[:, None], of
        kept = (a == first) & (b == second)
        allowed = allowed & (kept | (a == second) & (b == first))
    return allowed


def _update_row(network, y, states, top, bottom, key, conserved, sizes, power):
    """One pass over the pairs of neighbours of row ``y``, whose states are drawn from their distribution.

    The environments with an open site on either side of a bond give the amplitudes of all states of the
    pair at once. One of them is drawn, so nothing is rejected and nothing is divided. The environments on
    the right are needed anyway, and those of the drawn states are the environments of the next bond.

    A state ``u * sizes[1] + v`` has two labels: the row and the column state of a density matrix, or the
    physical and the Kraus state of a purification. ``sizes[1]`` is 1 for a ket.

    Args:
        network: a ``Ket`` or a ``Density``.
        states: (L,) state of every site of the row.
        top, bottom: boundaries above and below the row.
        conserved: number of labels that two sites can only exchange, which conserves their sums.
        sizes: sizes of the two labels.
        power: the rows are sampled from ``|amplitude| ** power``.

    Returns:
        The new states, the number of pairs that changed, the environments left of every column, and the
        logarithm of the absolute value of the closed row.
    """
    L = len(states)
    columns = [(x, top[x], bottom[x]) for x in range(L)]

    def to_left(right, inputs):
        (x, above, below), state = inputs
        opened = network.open_left(right, above, y, x, below)
        return normalize(opened[state])[0], opened

    # No bond has the first column on its right.
    _, opened = scan_columns(
        to_left, network.closed(), list(zip(columns[1:], states[1:])), reverse=True
    )

    def visit(carry, inputs):
        left, state = carry
        (x, above, below), behind, partner, key = inputs
        new = network.open_right(left, above, y, x, below)
        n = len(new)
        amplitudes = overlap(new.reshape(n, -1), behind.reshape(n, -1), "sa,ta->st")
        weights, _ = unit_scale(jnp.abs(amplitudes))
        if conserved:
            allowed = _exchanged((state, partner), sizes, conserved)
            weights = jnp.where(allowed, weights, 0)
        # The pair stays as it is if all amplitudes vanish.
        old = jnp.zeros_like(weights).at[state, partner].set(1)
        weights = jnp.where(jnp.any(weights > 0), weights, old)
        drawn = jax.random.categorical(key, power * jnp.log(weights).reshape(-1))
        s, t = (a.astype(states.dtype) for a in jnp.divmod(drawn, n))
        after, lognorm = normalize(new[s])
        moved = (s != state) | (t != partner)
        return (after, t), (left, s, moved, lognorm, jnp.abs(amplitudes[s, t]))

    bonds = zip(
        columns[:-1], opened, states[1:], jax.random.split(key, L - 1), strict=True
    )
    (left, end), out = scan_columns(visit, (network.closed(), states[0]), list(bonds))
    lefts, drawn, moved, lognorms, amplitudes = zip(*out, strict=True)
    log_abs = sum(lognorms[:-1]) + jnp.log(amplitudes[-1])
    return jnp.stack([*drawn, end]), sum(moved), [*lefts, left], log_abs


def sweep_rows(network, states, key, conserved, sizes, power=2):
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
            network, y, states[y], top, bottom, keys[y], conserved, sizes, power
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


def sweep(network, states, key, conserved, sizes, power=2):
    """One pass over the rows and one over the columns, that is over every pair of neighbours.

    Args:
        network: a ``Ket`` or a ``Density``.
        states: (L, L) states of one configuration.
        conserved, sizes: see ``_update_row``.
        power: sample from ``|amplitude| ** power``. Below 2, configurations near a node of the state are
            visited more often, and averages need the weights ``|amplitude| ** (2 - power)``.

    Returns:
        See ``sweep_rows``.
    """
    rest = conserved, sizes, power
    key_rows, key_columns = jax.random.split(key)
    states, changed, _ = sweep_rows(network, states, key_rows, *rest)
    turned = network.reflected()
    states, more, log_abs = sweep_rows(turned, states.T, key_columns, *rest)
    return states.T, changed + more, log_abs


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

    A pass over the lattice visits every horizontal and every vertical pair of neighbours in a fixed order, and
    ``sweep_size`` counts the passes. The environments of a pair give the amplitudes of all its states at
    once, and one of these states is drawn from their exact distribution, so nothing is rejected. This is
    Gibbs or heat-bath sampling. ``acceptance`` is the fraction of the pairs that changed. A pair costs the
    square of the number of local states, which counts both states of a density matrix, in time and in
    memory.
    The environments of a pair follow from those of the pair before it, so a pair costs a few small
    contractions instead of a whole network.

    The amplitudes carry the truncation error of the environments, as any truncated amplitude does. It
    decreases with the bond dimension ``chi`` of the boundaries.

    Args:
        hilbert: the Hilbert space.
        exchange: two neighbours only exchange their states, which conserves the magnetization. A pair
            exchanges the states of ``s``, of ``s'`` or of both. The magnetization of every chain then stays
            at its first value. To sample all sectors, as for a thermal state, use ``exchange=False``, and
            two neighbours can take any states.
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
            K, D = tensors.shape[3:5]
            tensors = tensors.reshape(*tensors.shape[:2], d * K, *tensors.shape[4:])
            return Ket.build(tensors, self.chi or 2 * D), (d, K)
        network = machine.apply(parameters, method=machine.network)
        if self.chi is not None:
            network = network.truncated(self.chi)
        return network, (d, d if isinstance(self.hilbert, DoubledHilbert) else 1)

    def _conserved(self):
        """See ``_update_row``. Nothing conserves the Kraus labels in general."""
        if not self.exchange:
            return 0
        return 1 if self.diagonal_of is not None else 2

    def _sample_next(self, machine, parameters, state):
        network, sizes = self._network(machine, parameters)
        conserved = self._conserved()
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
                qn, more, log_abs = sweep(network, qn, now, conserved, sizes, power)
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
        state = state.replace(
            σ=σ,
            log_prob=(power * log_abs).astype(state.log_prob.dtype),
            rng=rng,
            n_accepted_proc=state.n_accepted_proc + accepted,
            n_steps_proc=state.n_steps_proc
            + self.sweep_size * self.n_batches * 2 * L * (L - 1),
        )
        return state, (state.σ, state.log_prob)
