"""Independent samples of open matrix product states and density operators.

The probability of a configuration is itself a chain contraction. Its sum over all
sites to the right of a given one does not depend on the sample, so one pass over
the chain computes these sums and a second one draws every site from its exact
conditional probability. Metropolis chains instead contract the whole chain for
every proposal.
"""

from functools import partial

import jax
import jax.numpy as jnp
from netket.hilbert import DoubledHilbert
from netket.jax import batch_choice
from netket.jax.sharding import shard_along_axis
from netket.sampler import Sampler, SamplerState
from netket.utils import struct

from netketx.models import MPDOOpen, MPSOpen


class DirectSamplerState(SamplerState):
    rng: jax.Array = struct.field(
        sharded=struct.ShardedFieldSpec(
            sharded=True, deserialization_function="relaxed-rng-key"
        )
    )

    def __init__(self, rng):
        self.rng = rng
        super().__init__()


class DirectSampler(Sampler):
    r"""Draw independent samples of an ``MPSOpen`` or ``MPDOOpen``.

    The distribution is :math:`|\psi(s)|^2` for a pure state and
    :math:`|\rho(s, s')|^2` for a density operator, or :math:`\rho(s, s)` with
    ``diagonal=True``. ``model`` must be the module of the variational state: the
    sampler reads its tensors and not only its amplitudes.

    Like ``netket.sampler.ARDirectSampler`` it needs an unconstrained Hilbert space.
    The samples are independent, so ``n_chains`` changes only the shape of the
    batch; estimators that pair chains need an even number.

    For a bond dimension D the cost per sample and site grows as D² for a pure
    state and as D⁴ for a density operator. The sums over |ρ|² add D⁶ per site once
    per batch, and the site matrices of ρ take D⁴ numbers per site and label.
    """

    model: MPSOpen | MPDOOpen = struct.field(pytree_node=False)
    """The tensor network that is sampled."""
    diagonal: bool = struct.field(pytree_node=False)
    """Whether to sample the diagonal of a density operator."""
    n_chains: int = struct.field(pytree_node=False)
    """First axis of a batch of samples."""

    def __init__(
        self, model, *, diagonal: bool = False, n_chains: int = 16, dtype=None
    ):
        if not isinstance(model, MPSOpen | MPDOOpen):
            raise TypeError(
                f"Direct sampling needs an MPSOpen or MPDOOpen, not {type(model)}."
            )
        mixed = isinstance(model, MPDOOpen)
        if diagonal and not mixed:
            raise ValueError("Only a density operator has a diagonal to sample.")
        if not model.log_mode:
            raise ValueError("Direct sampling needs a model with log amplitudes.")
        hilbert = model.hilbert
        if hilbert.constrained:
            raise ValueError("Direct sampling needs an unconstrained Hilbert space.")
        if model.L not in (None, hilbert.size):
            raise ValueError("The chain must have one tensor per site.")
        super().__init__(
            DoubledHilbert(hilbert) if mixed and not diagonal else hilbert,
            machine_pow=1 if diagonal else 2,
            dtype=dtype,
        )
        self.model = model
        self.diagonal = diagonal
        self.n_chains = n_chains

    @property
    def is_exact(self) -> bool:
        return True

    def log_norm(self, parameters) -> jax.Array:
        """Logarithm of the sum of the unnormalized probabilities.

        This is log⟨ψ|ψ⟩, log tr ρ†ρ, or log tr ρ with ``diagonal=True``.
        """
        return _log_norm(self.model, self.diagonal, parameters)

    def _init_state(self, machine, parameters, key):
        return DirectSamplerState(key)

    def _reset(self, machine, parameters, state):
        return state

    @partial(
        jax.jit, static_argnames=("machine", "chain_length", "return_log_probabilities")
    )
    def _sample_chain(
        self, machine, parameters, state, chain_length, return_log_probabilities=False
    ):
        rng, key = jax.random.split(state.rng)
        chain = _site_matrices(self.model, self.diagonal, parameters)
        labels = _draw(key, chain, self.n_batches * chain_length, self.diagonal)
        hilbert = self.model.hilbert
        if isinstance(self.model, MPDOOpen) and not self.diagonal:
            labels = jnp.concatenate(jnp.divmod(labels, hilbert.local_size), axis=-1)
        samples = self.hilbert.local_indices_to_states(labels, dtype=self.dtype)
        samples = samples.reshape(self.n_batches, chain_length, self.hilbert.size)
        samples = shard_along_axis(samples, axis=0)
        state = state.replace(rng=rng)
        if return_log_probabilities:
            return (samples, self.log_pdf(machine)(parameters, samples)), state
        return samples, state


@jax.default_matmul_precision("highest")
def _site_matrices(model, diagonal, parameters):
    """The amplitude, or the diagonal of ρ, as one chain of matrices.

    Returns the boundary vectors [m, χ] around the bulk matrices [L - 2, m, χ, χ],
    with a label for each of the m local states and, for ρ(s, s'), with the label
    ``d * s + s'`` for a pair of them.
    """
    left, middle, right = model.apply(parameters, method=model.chain)
    if isinstance(model, MPSOpen):
        return left, middle, right
    d, D = left.shape[:2]
    if diagonal:
        vector, matrix = "sak,sbk->sab", "isack,isbdk->isabcd"
        m = d
    else:
        vector, matrix = "sak,tbk->stab", "isack,itbdk->istabcd"
        m = d * d
    left = jnp.einsum(vector, left, left.conj()).reshape(m, D * D)
    right = jnp.einsum(vector, right, right.conj()).reshape(m, D * D)
    middle = jnp.einsum(matrix, middle, middle.conj())
    return left, middle.reshape(-1, m, D * D, D * D), right


def _rescale(env, axis=None):
    scale = jnp.max(jnp.abs(env), axis=axis, keepdims=axis is not None)
    scale = jnp.where(scale > 0, scale, 1)
    return env / scale, jnp.log(scale)


def _right_sums(chain, diagonal):
    """The probability summed over the sites to the right of each bond.

    A bond has a vector [χ] if the probability is linear in the chain, and a
    matrix [χ, χ] if it is the square of its modulus. Returns the sums of the
    bonds to the right of sites 0 to L - 2, each divided by a positive factor, and
    the logarithm of the product of all factors.
    """
    _, middle, right = chain
    last = right.sum(0) if diagonal else right.T @ right.conj()

    def absorb(env, w):
        if diagonal:
            new = jnp.einsum("xab,b->a", w, env)
        else:
            new = jnp.einsum("xac,cd,xbd->ab", w, env, w.conj(), optimize=True)
        new, log_scale = _rescale(new)
        return new, (new, log_scale)

    last, log_scale = _rescale(last)
    _, (envs, log_scales) = jax.lax.scan(absorb, last, middle, reverse=True)
    return jnp.concatenate((envs, last[None])), log_scale + log_scales.sum()


def _weights(vectors, env, diagonal):
    """Probability, up to a factor, of every label from vectors [n, m, χ]."""
    if diagonal:
        weights = (vectors @ env).real
    else:
        weights = jnp.sum((vectors @ env) * vectors.conj(), axis=-1).real
    return jnp.clip(weights, min=0)  # Rounding can make a zero negative.


@partial(jax.jit, static_argnums=(0, 1))
@jax.default_matmul_precision("highest")
def _log_norm(model, diagonal, parameters):
    chain = _site_matrices(model, diagonal, parameters)
    envs, log_scale = _right_sums(chain, diagonal)
    return jnp.log(_weights(chain[0][None], envs[0], diagonal).sum()) + log_scale


@jax.default_matmul_precision("highest")
def _draw(key, chain, n, diagonal):
    """Labels [n, L] of independent samples."""
    left, middle, right = chain
    envs, _ = _right_sums(chain, diagonal)
    keys = jax.random.split(key, len(middle) + 2)

    def choose(key, vectors, env):
        weights = _weights(vectors, env, diagonal)
        labels = batch_choice(key, jnp.arange(weights.shape[1]), weights)
        vector = jnp.take_along_axis(vectors, labels[:, None, None], axis=1)[:, 0]
        return _rescale(vector, axis=1)[0], labels

    def step(vector, x):
        w, env, key = x
        return choose(key, jnp.einsum("na,xab->nxb", vector, w), env)

    start = shard_along_axis(jnp.broadcast_to(left, (n, *left.shape)), axis=0)
    vector, head = choose(keys[0], start, envs[0])
    vector, bulk = jax.lax.scan(step, vector, (middle, envs[1:], keys[1:-1]))
    # The last site closes the chain, so its vectors have a trivial bond.
    ends = (vector @ right.T)[..., None]
    _, tail = choose(keys[-1], ends, jnp.ones((1,) if diagonal else (1, 1)))
    return jnp.concatenate((head[:, None], bulk.T, tail[:, None]), axis=1)
