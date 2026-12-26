"""What the drivers with a factorized Jacobian share."""

from netketx.operator import NetworkOperator


def energies_and_jacobian(state, operator, dtype, sample):
    """Local estimators and the Jacobian on the samples of ``state``.

    The energies share the contractions of the derivatives if ``operator`` is a
    ``NetworkOperator`` with the precision ``dtype``.

    Args:
        sample: a function of the samples and the terms, or None, that returns the local estimators
            or None, and the Jacobian.

    Returns:
        The flattened samples, the local estimators and the Jacobian.
    """
    samples = state.samples.reshape(-1, state.hilbert.size)
    shared = (
        isinstance(operator, NetworkOperator) and operator.contraction_dtype == dtype
    )
    terms = operator.terms(state.model) if shared else None
    local_energies, jacobian = sample(samples, terms)
    if shared:
        local_energies = local_energies.reshape(state.samples.shape[:-1])
    else:
        local_energies = state.local_estimators(operator)
        local_energies = getattr(local_energies, "data", local_energies)
    return samples, local_energies, jacobian
