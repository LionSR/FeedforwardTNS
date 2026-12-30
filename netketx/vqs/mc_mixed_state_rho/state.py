import jax
from flax import serialization
from netket.jax import PRNGKey

from netketx import nn

from ..mc_mixed_state.state import MCMixedState, _deserialize_mixed, _serialize_mixed
from ..mc_state_psi import MCStatePsi


class MCMixedStateRho(MCMixedState):
    """Mixed state of a legacy model that returns ρ̃(s, s') instead of its logarithm.

    It takes the arguments of :class:`MCMixedState` and has the same methods, for the
    Rényi order two only.
    """

    raw = True

    def __init__(self, sampler, model=None, *, seed=None, sampler_seed=None, **kwargs):
        if kwargs.get("order", 2) != 2:
            raise ValueError("Raw amplitudes support the Rényi order two only.")
        # NetKet splits these seeds again: a stored seed keeps its random streams.
        seed, seed_diag = jax.random.split(PRNGKey(seed))
        sampler_seed_diag = None
        if sampler_seed is not None:
            sampler_seed, sampler_seed_diag = jax.random.split(PRNGKey(sampler_seed))
        super().__init__(sampler, model, seed=seed, sampler_seed=sampler_seed, **kwargs)
        # NetKet makes the diagonal an MCState, whose estimators expect logarithms.
        log = self._diagonal
        self._diagonal = MCStatePsi(
            log.sampler,
            apply_fun=log._apply_fun,
            variables=self.variables,
            n_samples=log.n_samples,
            n_discard_per_chain=log.n_discard_per_chain,
            chunk_size=log.chunk_size,
            mutable=log.mutable,
            training_kwargs=log.training_kwargs,
            seed=seed_diag,
            sampler_seed=sampler_seed_diag,
        )

    def to_matrix(self, normalize: bool = True) -> jax.Array:
        return nn.to_matrix(
            self.hilbert,
            self._apply_fun,
            self.variables,
            normalize=normalize,
            chunk_size=self.chunk_size,
        )

    def to_array(self, normalize: bool = True) -> jax.Array:
        return nn.to_array(
            self.hilbert,
            self._apply_fun,
            self.variables,
            normalize=normalize,
            chunk_size=self.chunk_size,
        )


# Flax looks serializers up by exact type, so subclasses register their own.
serialization.register_serialization_state(
    MCMixedStateRho, _serialize_mixed, _deserialize_mixed
)
