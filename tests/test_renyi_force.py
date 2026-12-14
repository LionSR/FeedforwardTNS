"""Check thermal forces with independent frozen-sample reweighting, not ED."""

import jax
import jax.numpy as jnp
import netket as nk
import numpy as np
import pytest
from jax.flatten_util import ravel_pytree

from examples.spin_sbs.ising import make_driver, system


@pytest.mark.parametrize("chunk", [None, 4, 8])
def test_renyi_force(chunk):
    v = make_driver(
        L=2,
        pattern="lines",
        encoder="graph",
        bond_dim=2,
        beta_r=0.4,
        initial_overlap=0.6,
        chains=4,
        samples=16,
        seed=234,
        lr=0.002,
    ).state
    h = system(2)[-1]
    v.n_samples_diag = 24
    p = v.diagonal.samples
    q = v.samples.reshape(-1, 8)
    s = p.reshape(-1, 4)
    ss = jnp.concatenate((s, s), axis=1)
    t, elements = h.get_conn_padded(s)
    pairs = jnp.concatenate([t, jnp.broadcast_to(s[:, None, :], t.shape)], axis=-1)
    params, unpack = ravel_pytree(v.parameters)

    def r(w, pairs):
        return jnp.exp(v.model.apply({"params": unpack(w)}, pairs))

    p0, q0 = r(params, ss).real, r(params, q)

    def objective(w, beta):
        # Importance ratios for the trace, energy numerator and squared norm.
        z = (r(w, ss).real / p0).mean()
        e = ((elements * r(w, pairs)).sum(-1) / p0).real.mean() / z
        purity_ratio = (jnp.abs(r(w, q) / q0) ** 2).mean() / z**2
        return beta * e + jnp.log(purity_ratio)

    loc = ((elements * r(params, pairs)).sum(-1) / p0).reshape(p.shape[:-1])
    reference = nk.stats.statistics(loc)
    np.testing.assert_allclose(
        nk.vqs.expect(v, h, chunk).mean, reference.mean, atol=1e-12
    )

    v.chunk_size_grad = chunk
    for beta in (0.0, 0.4):
        stats, grad = v.free_energy_and_grad(h, beta)
        np.testing.assert_allclose(stats.mean, reference.mean, atol=1e-12)
        np.testing.assert_allclose(
            stats.error_of_mean, reference.error_of_mean, atol=1e-12
        )
        np.testing.assert_allclose(
            ravel_pytree(grad)[0], jax.grad(objective)(params, beta), atol=1e-10
        )


def test_phase_force():
    """For a phase on one spin, d⟨−3X⟩/dα = 6 sin(2α) on every draw."""
    from flax import linen as nn

    from netketx.sampler import renyi_samplers
    from netketx.vqs import MCMixedState

    class PhaseKernel(nn.Module):
        @nn.compact
        def __call__(self, x):
            angle = self.param("angle", lambda key: jnp.array(0.37))
            return 1j * angle * (x[..., 0] - x[..., 4])

    graph, hi, h = system(2)
    q, p = renyi_samplers(hi, graph, n_chains=4)
    state = MCMixedState(q, PhaseKernel(), sampler_diag=p, n_samples=16, seed=5)
    for chunk in (None, 4):
        state.chunk_size_grad = chunk
        _, grad = state.free_energy_and_grad(h, 0.4)
        np.testing.assert_allclose(
            grad["angle"], 0.4 * 6 * np.sin(2 * 0.37), atol=1e-12
        )


def test_thermal_entropy_on_independent_chains():
    """The two-layer transfer for noiseless line strings is r² per unequal site."""
    v = make_driver(
        L=2,
        pattern="lines",
        encoder="bare",
        bond_dim=2,
        beta_r=0.4,
        initial_overlap=0.6,
        chains=8,
        samples=128,
        seed=3,
        lr=0.002,
    ).state
    v.parameters = jax.tree.map(jnp.zeros_like, v.parameters)
    x, y = jnp.split(v.diagonal.samples, 2, axis=0)
    ratios = np.asarray(0.6 ** (4 * jnp.sum(x != y, axis=-1)))
    # LocalEstimatorsBatch uses deviations of the independent chain means,
    # not statistics()'s adaptive blocking of scalar time series.
    means = ratios.mean(axis=1)
    expected = means.mean()
    error = np.linalg.norm(means - expected) / len(means)
    for chunk in (None, 8):
        v.chunk_size_entropy = chunk
        entropy, purity = v.entropy()
        np.testing.assert_allclose(v.purity().mean, expected, atol=1e-12)
        np.testing.assert_allclose(purity.mean, expected, atol=1e-12)
        np.testing.assert_allclose(entropy.mean, -np.log(expected), atol=1e-12)
        np.testing.assert_allclose(entropy.error_of_mean, error / expected, rtol=1e-10)
