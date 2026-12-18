"""Products of models that read the same configuration."""

import math

from flax import linen as nn


class Product(nn.Module):
    """ψ = Π ψᵢ: a sum of the factors' outputs in log mode, a product otherwise."""

    factors: tuple[nn.Module, ...]
    log_mode: bool = True

    def __call__(self, x):
        outputs = [factor(x) for factor in self.factors]
        return sum(outputs) if self.log_mode else math.prod(outputs)
