"""Metropolis sweeps of string-bond states and MPS that reuse the partial products of every chain."""

from typing import Any

import jax
import jax.numpy as jnp
from netket.hilbert import DoubledHilbert
from netket.sampler import MetropolisSampler
from netket.sampler.rules import LocalRule
from netket.utils import struct

from netketx._batch import in_chunks
from netketx.chains.schedule import schedule
from netketx.models.utils import local_indices

from ._sweep import reset_without_amplitudes


class MetropolisStrings(MetropolisSampler):
    r"""Metropolis sampler of :math:`|\psi|^p` for the models of ``netketx`` that are products of chains.

    The power is ``machine_pow``, 2 by default. A move at one or two sites changes only the chains through
    them, and each chain keeps the partial products to both sides of the last move. ``sweep_size`` counts
    passes over all moves, in an order that keeps the next move on every chain close to the last one. This
    fixed order leaves the distribution invariant, as a random one does.

    For pure states and for the diagonal of a density matrix, the flip of a spin and an exchange have a
    single alternative. They are accepted with the probability :math:`r / (1 + r)` of the heat bath, where
    :math:`r` is the ratio of the probabilities. With :math:`\min(1, r)` a pass would flip almost every
    spin at a high temperature, and the next one would flip it back.

    Args:
        hilbert: the Hilbert space of the samples. For a density matrix it is a ``DoubledHilbert``, and the
            two labels of a site are treated as one state.
        graph: exchange the states of the two sites of every edge, which conserves the magnetization. For a
            density matrix the row labels, the column labels or both are exchanged. Without a graph the
            states of single sites are redrawn.
        contraction_dtype: precision of the contraction, by default that of the model.
        impl: implementation of the contractions, see ``netketx.chains.kernels``.
        chunk_size: number of chains per device that move at once. The one of the ``MCState`` does not reach
            the sampler.
        diagonal_of: the model of a density matrix. The sampler then draws the states ``s`` of ``hilbert``,
            its physical space, from :math:`\rho(s, s)^p`. ``MCMixedState`` passes its model to its
            default ``sampler_diag`` and uses :math:`p = 1`. The model is needed here because the sampler
            works with its tensors, and ``MCMixedState.diagonal`` has only a function.
    """

    moves: tuple = struct.field(pytree_node=False)
    exchange: bool = struct.field(pytree_node=False)
    contraction_dtype: Any = struct.field(pytree_node=False)
    impl: str = struct.field(pytree_node=False)
    diagonal_of: Any = struct.field(pytree_node=False)

    def __init__(
        self,
        hilbert,
        *,
        graph=None,
        sweep_size=1,
        contraction_dtype=None,
        impl="auto",
        diagonal_of=None,
        **kwargs,
    ):
        doubled = isinstance(hilbert, DoubledHilbert)
        if doubled and diagonal_of is not None:
            raise ValueError("The diagonal has the states of the physical space.")
        sites = hilbert.size // 2 if doubled else hilbert.size
        self.exchange = graph is not None
        if graph is None:
            self.moves = tuple((i, i) for i in range(sites))
        else:
            self.moves = tuple(tuple(sorted(map(int, edge))) for edge in graph.edges())
        self.contraction_dtype = contraction_dtype
        self.impl = impl
        self.diagonal_of = diagonal_of
        super().__init__(hilbert, LocalRule(), sweep_size=sweep_size, **kwargs)

    _reset = reset_without_amplitudes

    def _sample_next(self, machine, parameters, state):
        model = machine if self.diagonal_of is None else self.diagonal_of
        network = model.apply(
            parameters, self.contraction_dtype, self.impl, method=model.network
        )
        if self.diagonal_of is not None:
            network = network.diagonal()
        doubled = isinstance(self.hilbert, DoubledHilbert)
        d = self.hilbert.local_size
        sizes = (d, d if doubled else 1)
        plan = schedule(network.paths, self.moves, self.sweep_size)
        rng, key_accept, key_propose = jax.random.split(state.rng, 3)
        labels, _ = local_indices(self.hilbert, state.σ)
        # The samples can be stored in eight bits, too few for the counts and joint labels.
        labels = labels.astype(jnp.int32)
        if doubled:
            rows, columns = jnp.split(labels, 2, axis=-1)
            labels = rows * d + columns
        shape = len(labels), len(plan.moves)
        # See ``kernels.einsum.propose``.
        if not self.exchange:
            bounds = 1, sizes[0] * sizes[1]
        else:
            bounds = 0, 3 if doubled else 1
        uniforms = jax.random.uniform(key_accept, shape, jnp.float32)
        if bounds[1] - bounds[0] == 1:
            # ``u < r / (1 + r)``, solved for the ratio of the probabilities.
            uniforms = uniforms / (1 - uniforms)
        # ``u < ratio ** power``, solved for the ratio of the amplitudes.
        uniforms = uniforms ** (1 / self.machine_pow)
        proposals = jax.random.randint(key_propose, shape, *bounds, labels.dtype)

        def advance(network, labels, uniforms, proposals):
            labels, accepted = network.kernel.sweep(
                network, plan, labels, uniforms.T, proposals.T, sizes
            )
            return labels, accepted, network.log_amplitude(labels).real

        labels, accepted, log_abs = in_chunks(
            advance, (False, True, True, True), self.chunk_size
        )(network, labels, uniforms, proposals)
        if doubled:
            labels = jnp.concatenate(jnp.divmod(labels, d), axis=-1)
        σ = self.hilbert.local_indices_to_states(labels, dtype=state.σ.dtype)
        state = state.replace(
            σ=σ,
            log_prob=(self.machine_pow * log_abs).astype(state.log_prob.dtype),
            rng=rng,
            n_accepted_proc=state.n_accepted_proc + accepted,
            n_steps_proc=state.n_steps_proc + self.n_batches * len(plan.moves),
        )
        return state, (state.σ, state.log_prob)
