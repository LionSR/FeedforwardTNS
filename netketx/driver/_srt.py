"""What the drivers with a factorized Jacobian share."""


def energies_and_jacobian(state, operator, kind, dtype, sample):
    """Local estimators and the Jacobian on the samples of ``state``.

    The energies share the contractions of the derivatives if ``operator`` is a ``kind`` with the
    precision ``dtype``.

    Args:
        sample: a function of the samples and the terms, or None, that returns the local estimators
            without the constant, or None, and the Jacobian.

    Returns:
        The flattened samples, the local estimators and the Jacobian.
    """
    samples = state.samples.reshape(-1, state.hilbert.size)
    shared = isinstance(operator, kind) and operator.contraction_dtype == dtype
    local_energies, jacobian = sample(samples, operator.terms if shared else None)
    if shared:
        local_energies = local_energies + operator.constant
        local_energies = local_energies.reshape(state.samples.shape[:-1])
    else:
        local_energies = state.local_estimators(operator)
        local_energies = getattr(local_energies, "data", local_energies)
    return samples, local_energies, jacobian
