"""Closed cycles of configurations, the integrand of tr ρⁿ."""

from dataclasses import dataclass
from typing import Any

import jax.numpy as jnp


def cycle_pairs(x, order):
    """Neighboring replicas: [..., order * sites] to [..., order, 2 * sites]."""
    x = x.reshape(*x.shape[:-1], order, -1)
    return jnp.concatenate((x, jnp.roll(x, -1, axis=-2)), axis=-1)


@dataclass(frozen=True)
class Cycle:
    """log[ρ̃(s₁, s₂) ρ̃(s₂, s₃) ⋯ ρ̃(sₙ, s₁)] with the variables of the kernel log ρ̃."""

    kernel: Any
    order: int

    def init(self, rngs, x, **kwargs):
        return self.kernel.init(rngs, cycle_pairs(x, self.order)[..., 0, :], **kwargs)

    def apply(self, variables, x, **kwargs):
        pairs = cycle_pairs(x, self.order)
        out = self.kernel.apply(variables, pairs.reshape(-1, pairs.shape[-1]), **kwargs)
        # With mutable collections the kernel returns (values, updates).
        values, *rest = out if isinstance(out, tuple) else (out,)
        total = values.reshape(pairs.shape[:-1]).sum(-1)
        return (total, *rest) if rest else total
