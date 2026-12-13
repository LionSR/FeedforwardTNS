"""Optional NetKet diagnostics, independent of fixed-budget validation."""

import math

import netket as nk


def _number(value):
    value = float(value)
    return value if math.isfinite(value) else None


def _mixing(state, observable):
    """Probe a single scalar channel; this is not a test of every slow mode."""
    warm, _ = state.thermalise(observable, verbose=False, max_chain_length=256)
    stats, _ = state.check_mc_convergence(observable, max_chain_length=512)
    return {
        "warmup_rhat": _number(warm.R_hat),
        "rhat": _number(stats.R_hat),
        # NetKet may coarsen the diagnostic sweep, so this is not in raw moves.
        "tau_acf_diagnostic_intervals": _number(stats.tau_corr_acf),
    }


def diagnose(probe, hamiltonian, *, seed, atol_per_site=0.005):
    """Run after measuring a fresh validation state, never on a training chain."""
    mixed = isinstance(probe, nk.vqs.MCMixedState)
    physical = probe.diagonal if mixed else probe
    n = physical.hilbert.size
    # Keep diagnostic batches bounded even when the validation batch is large.
    physical.chain_length = 32
    z = nk.operator.spin.sigmaz
    result = {"P_z0" if mixed else "psi_z0": _mixing(physical, z(physical.hilbert, 0))}
    if mixed:
        # A plain MCState on the doubled space targets |R|². MCMixedState
        # evaluates physical operators on its diagonal, not on this chain.
        replica = nk.vqs.MCState(
            probe.sampler,
            probe.model,
            variables=probe.variables,
            n_samples=32 * probe.sampler.n_chains,
            seed=seed,
        )
        overlap = z(replica.hilbert, 0) @ z(replica.hilbert, n)
        result["Q_z0_z0prime"] = _mixing(replica, overlap)
        return result

    precision = physical.expect_to_precision(
        hamiltonian, atol=n * atol_per_site, max_iter=32, verbose=False
    ).get_stats()
    result["adaptive_energy_per_site"] = {
        "mean": _number(precision.mean.real / n),
        "se": _number(precision.error_of_mean / n),
        "atol": atol_per_site,
        "met": bool(precision.error_of_mean <= n * atol_per_site),
    }
    # Tr(H)=0 in the full Ising Hilbert space. Use the same draws for the
    # nonlinear observables; NetKet propagates covariance between channels.
    for key, op in [
        ("vscore", nk.observable.VScore(hamiltonian, trace_diagonal=0.0)),
        (
            "variance",
            nk.observable.VarianceObservable(hamiltonian, use_Oloc_squared=True),
        ),
    ]:
        stats = physical.expect(op)
        result[key] = {
            "mean": _number(stats.mean.real),
            "se": _number(stats.error_of_mean),
        }
    return result
