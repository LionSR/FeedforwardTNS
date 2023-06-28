import netket as nk

import jax
from jax import numpy as jnp
import numpy as np
from jax import vmap


def gamma(vstate, x, y):
    logσ_σp = vstate.log_value(jnp.hstack((x, y)))
    logσp_σ = jnp.conj(logσ_σp)
    logσ_σ = vstate.log_value(jnp.hstack((x, x)))
    logσp_σp = vstate.log_value(jnp.hstack((y, y)))

    return jnp.exp(jnp.real(logσp_σ + logσ_σp - logσ_σ - logσp_σp))


def entropy_sample(vstate):
    """
    Entropy of the variational state
    """
    f = lambda x, y: gamma(vstate, x, y)
    mp = vmap(vmap(f, (None, 0)), (0, None))

    σ0 = vstate.diagonal.samples
    σ0_shape = σ0.shape
    if jnp.ndim(σ0) != 2:
        σ0 = σ0.reshape((-1, σ0_shape[-1]))

    n_samples = σ0.shape[0] // 2
    σ = σ0[0:n_samples, :]
    σp = σ0[n_samples : 2 * n_samples, :]

    purity = mp(σ, σp)
    purity_stats = nk.stats.statistics(purity)
    entropy_stats = nk.stats.Stats(
        -np.log(purity_stats.mean),
        purity_stats.error_of_mean / purity_stats.mean,
        purity_stats.variance / (purity_stats.mean),
        purity_stats.tau_corr,
        purity_stats.R_hat,
    )

    return entropy_stats, purity_stats


### legacy implementations


# might not work after netket#1502
def entropy_sample_cross0(vstate):
    f = lambda x, y: gamma(vstate, x, y)
    mp = vmap(vmap(f, (None, 0)), (0, None))

    σ = vstate.diagonal.samples
    n_chains = σ.shape[0]
    if σ.ndim >= 3:
        σ = jax.lax.collapse(σ, 0, 2)

    purity = mp(σ, σ)
    purity_stats = nk.stats.statistics(purity)
    entropy_stats = nk.stats.Stats(
        -np.log(purity_stats.mean),
        purity_stats.error_of_mean / purity_stats.mean,
        purity_stats.variance / (purity_stats.mean),
        purity_stats.tau_corr,
        purity_stats.R_hat,
    )

    return entropy_stats, purity_stats


# might not work after netket#1502
def entropy_sample_cross(vstate, n_samples_diag=1024):
    f = lambda x, y: gamma(vstate, x, y)
    mp = vmap(vmap(f, (None, 0)), (0, None))

    σ = vstate.diagonal.sample(n_samples=n_samples_diag)
    n_chains = σ.shape[0]
    if σ.ndim >= 3:
        σ = jax.lax.collapse(σ, 0, 2)

    purity = mp(σ, σ)
    purity_stats = nk.stats.statistics(purity)
    entropy_stats = nk.stats.Stats(
        -np.log(purity_stats.mean),
        purity_stats.error_of_mean / purity_stats.mean,
        purity_stats.variance / (purity_stats.mean),
        purity_stats.tau_corr,
        purity_stats.R_hat,
    )

    return entropy_stats, purity_stats


# might not work after netket#1502
def entropy_sample_cross1(vstate, n_samples_diag=1024):
    f = lambda x, y: vstate.log_value(jnp.hstack((x, y)))
    mp = vmap(vmap(f, (None, 0)), (0, None))

    σ = vstate.diagonal.sample(n_samples=n_samples_diag)
    n_chains = σ.shape[0]
    if σ.ndim >= 3:
        σ = jax.lax.collapse(σ, 0, 2)

    logσ_σp = mp(σ, σ)
    logσp_σ = jnp.conj(logσ_σp)

    σ_σ = jnp.hstack((σ, σ))
    logσ_σ = vstate.log_value(σ_σ)
    logσp_σp = logσ_σ

    purity = logσp_σ + logσ_σp - logσ_σ
    purity = jnp.transpose(purity) - logσ_σ
    purity = jnp.real(jnp.exp(purity))
    purity_stats = nk.stats.statistics(purity)
    entropy_stats = nk.stats.Stats(
        -np.log(purity_stats.mean),
        purity_stats.error_of_mean / purity_stats.mean,
        purity_stats.variance / (purity_stats.mean),
        purity_stats.tau_corr,
        purity_stats.R_hat,
    )

    return entropy_stats, purity_stats


# might not work after netket#1502
def entropy_sample_cross2(vstate, n_samples_diag=1024):
    σ = vstate.diagonal.sample(n_samples=n_samples_diag)
    n_chains = σ.shape[0]
    if σ.ndim >= 3:
        σ = jax.lax.collapse(σ, 0, 2)

    σ_shape = σ.shape

    σ_σp = jnp.hstack(
        (
            jnp.repeat(σ, σ.shape[0], 0),
            jnp.stack((σ,) * σ.shape[0]).reshape(-1, σ.shape[1]),
        )
    )
    σ_σp = σ_σp.reshape([σ_shape[0], σ_shape[0], -1])
    logσ_σp = vstate.log_value(σ_σp)
    logσp_σ = jnp.conj(logσ_σp)

    σ_σ = jnp.hstack((σ, σ))
    logσ_σ = vstate.log_value(σ_σ)
    logσp_σp = logσ_σ

    purity = logσp_σ + logσ_σp - logσ_σ
    purity = jnp.transpose(purity) - logσ_σ
    purity = jnp.real(jnp.exp(purity))
    purity_stats = nk.stats.statistics(purity)
    entropy_stats = nk.stats.Stats(
        -np.log(purity_stats.mean),
        purity_stats.error_of_mean / purity_stats.mean,
        purity_stats.variance / (purity_stats.mean),
        purity_stats.tau_corr,
        purity_stats.R_hat,
    )

    return entropy_stats, purity_stats


##


def entropy_sample0(vstate):
    σ = vstate.diagonal.samples
    vstate.diagonal.sample()
    σp = vstate.diagonal.samples

    n_chains = σ.shape[0]
    if σ.ndim >= 3:
        σ = jax.lax.collapse(σ, 0, 2)

    σp_shape = σp.shape
    if jnp.ndim(σp) != 2:
        σp = σp.reshape((-1, σp_shape[-1]))

    σ_σ = jnp.hstack((σ, σ))
    σp_σp = jnp.hstack((σp, σp))
    σ_σp = jnp.hstack((σ, σp))

    logσ_σ = vstate.log_value(σ_σ)
    logσp_σp = vstate.log_value(σp_σp)
    logσ_σp = vstate.log_value(σ_σp)
    logσp_σ = jnp.conj(logσ_σp)
    purity = jnp.real(jnp.exp(logσ_σp + logσp_σ - logσ_σ - logσp_σp))
    purity_stats = nk.stats.statistics(purity)
    entropy_stats = nk.stats.Stats(
        -np.log(purity_stats.mean),
        purity_stats.error_of_mean / purity_stats.mean,
        purity_stats.variance / (purity_stats.mean),
        purity_stats.tau_corr,
        purity_stats.R_hat,
    )

    return entropy_stats, purity_stats


def entropy_sample1(vstate):
    σ = vstate.diagonal.samples
    vstate.diagonal.sample(n_samples=vstate.n_samples_diag)
    σp = vstate.diagonal.samples

    n_chains = σ.shape[0]
    if σ.ndim >= 3:
        σ = jax.lax.collapse(σ, 0, 2)

    σp_shape = σp.shape
    if jnp.ndim(σp) != 2:
        σp = σp.reshape((-1, σp_shape[-1]))

    σ_σ = jnp.hstack((σ, σ))
    σp_σp = jnp.hstack((σp, σp))
    σ_σp = jnp.hstack((σ, σp))

    logσ_σ = vstate.log_value(σ_σ)
    logσp_σp = vstate.log_value(σp_σp)
    logσ_σp = vstate.log_value(σ_σp)
    logσp_σ = jnp.conj(logσ_σp)
    purity = jnp.real(jnp.exp(logσ_σp + logσp_σ - logσ_σ - logσp_σp))
    purity_stats = nk.stats.statistics(purity)
    entropy_stats = nk.stats.Stats(
        -np.log(purity_stats.mean),
        purity_stats.error_of_mean / purity_stats.mean,
        purity_stats.variance / (purity_stats.mean),
        purity_stats.tau_corr,
        purity_stats.R_hat,
    )

    return entropy_stats, purity_stats


def entropy_sample2(vstate):
    σ0 = vstate.diagonal.samples
    σ0_shape = σ0.shape
    if jnp.ndim(σ0) != 2:
        σ0 = σ0.reshape((-1, σ0_shape[-1]))

    n_samples = σ0.shape[0] // 2
    σ = σ0[0:n_samples, :]
    σp = σ0[n_samples : 2 * n_samples, :]

    σ_σ = jnp.hstack((σ, σ))
    σp_σp = jnp.hstack((σp, σp))
    σ_σp = jnp.hstack((σ, σp))

    logσ_σ = vstate.log_value(σ_σ)
    logσp_σp = vstate.log_value(σp_σp)
    logσ_σp = vstate.log_value(σ_σp)
    logσp_σ = jnp.conj(logσ_σp)
    purity = jnp.real(jnp.exp(logσ_σp + logσp_σ - logσ_σ - logσp_σp))
    purity_stats = nk.stats.statistics(purity)
    entropy_stats = nk.stats.Stats(
        -np.log(purity_stats.mean),
        purity_stats.error_of_mean / purity_stats.mean,
        purity_stats.variance / (purity_stats.mean),
        purity_stats.tau_corr,
        purity_stats.R_hat,
    )

    return entropy_stats, purity_stats


def entropy_offdiagonal_sample(vstate):
    σ_σp = vstate.samples
    σ_σp_shape = σ_σp.shape
    if jnp.ndim(σ_σp) != 2:
        σ_σp = σ_σp.reshape((-1, σ_σp_shape[-1]))

    N = vstate.hilbert_physical.size
    σ = σ_σp[:, :N]
    σp = σ_σp[:, N:]

    σ_σ = jnp.hstack((σ, σ))
    σp_σp = jnp.hstack((σp, σp))

    logσ_σ = vstate.log_value(σ_σ)
    logσp_σp = vstate.log_value(σp_σp)
    logσ_σp = vstate.log_value(σ_σp)
    logσp_σ = jnp.conj(logσ_σp)

    inv_puritys = jnp.exp(logσ_σ + logσp_σp - logσ_σp - logσp_σ)
    inv_purity = jnp.mean(inv_puritys)
    purity = jnp.real(1 / inv_purity)
    entropy = -jnp.log(purity)
    return entropy, purity
