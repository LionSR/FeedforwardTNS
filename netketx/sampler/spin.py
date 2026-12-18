"""Single-copy proposal mixtures, composed from public NetKet rules."""

from collections.abc import Mapping

import netket as nk


def weighted_spin_exchange(
    hilbert: nk.hilbert.Spin,
    weights: Mapping[tuple[int, int], float],
    *,
    flip_probability: float = 0.0,
    **sampler_options,
) -> nk.sampler.MetropolisSampler:
    """Propose weighted unlike-spin swaps at fixed magnetization.

    Give one positive weight per undirected pair. NetKet normalizes over
    eligible swaps and includes the resulting Hastings correction. In the
    zero-magnetization sector a global spin inversion can be attempted with
    probability `flip_probability` at each step. This changes neither the
    support nor the target: the inversion still has to pass Metropolis.

    For single-copy log amplitudes. Exchange alone cannot sample a full
    thermal trace, and a shared two-copy move has its own proposal ratio.
    """
    if not 0 <= flip_probability < 1:
        raise ValueError("Keep a nonzero exchange probability.")
    rule = nk.sampler.rules.ExchangeRule(
        clusters=list(weights), probabilities=list(map(float, weights.values()))
    )
    if flip_probability:
        if hilbert.constraint != nk.hilbert.constraint.SumConstraint(0):
            raise ValueError("Global inversion requires the zero-magnetization sector.")
        rule = nk.sampler.rules.MultipleRules(
            (rule, nk.sampler.rules.GlobalSpinFlipRule()),
            (1 - flip_probability, flip_probability),
        )
    return nk.sampler.MetropolisSampler(hilbert, rule, **sampler_options)
