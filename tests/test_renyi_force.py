"""Check thermal forces with independent frozen-sample reweighting, not ED."""

import jax
import jax.numpy as jnp
import netket as nk
import numpy as np
import pytest
from flax import linen as nn
from jax.flatten_util import ravel_pytree
from jax.nn.initializers import normal

from examples.spin_sbs.ising import make_driver, system
from netketx.models import MPDOOpen
from netketx.observable import FreeEnergy, TargetEnergy
from netketx.sampler import ExactSampler, MetropolisStrings, renyi_samplers
from netketx.vqs import (
    MCMixedState,
    MCMixedStateRho,
    annealed_entropy,
    energy_and_grad,
)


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
        stats, grad = energy_and_grad(v, FreeEnergy(h, beta))
        np.testing.assert_allclose(stats.mean, reference.mean, atol=1e-12)
        np.testing.assert_allclose(
            stats.error_of_mean, reference.error_of_mean, atol=1e-12
        )
        np.testing.assert_allclose(
            ravel_pytree(grad)[0], jax.grad(objective)(params, beta), atol=1e-10
        )


def test_complex_parameter_force():
    """Complex parameters: the force is ∂F/∂w* of the frozen-sample objective.

    The sampled energy has an imaginary part; only its real part is the
    baseline of the trace derivative.
    """
    from netketx.models import BackflowSBS, GraphFeatures, strings
    from netketx.sampler import renyi_samplers
    from netketx.vqs import MCMixedState

    graph, hi, h = system(2)
    dtype = jnp.complex128
    encoder = GraphFeatures(tuple(map(tuple, graph.edges())), param_dtype=dtype)
    model = BackflowSBS(
        hi,
        strings((2, 2), "lines"),
        2,
        encoder,
        kraus_dim=2,
        param_dtype=dtype,
        initial_overlap=0.6,
    )
    q, p = renyi_samplers(hi, graph, n_chains=4)
    v = MCMixedState(q, model, sampler_diag=p, n_samples=16, n_samples_diag=24, seed=1)
    noise = np.random.default_rng(0)
    v.parameters = jax.tree.map(
        lambda a: (
            a + 0.1 * (noise.normal(size=a.shape) + 1j * noise.normal(size=a.shape))
        ),
        v.parameters,
    )
    s = v.diagonal.samples.reshape(-1, 4)
    ss = jnp.concatenate((s, s), axis=1)
    pairs_q = v.samples.reshape(-1, 8)
    t, elements = h.get_conn_padded(s)
    pairs = jnp.concatenate([t, jnp.broadcast_to(s[:, None, :], t.shape)], axis=-1)
    params, unpack = ravel_pytree(v.parameters)

    def r(w, x):
        return jnp.exp(v.model.apply({"params": unpack(w)}, x))

    p0, q0 = r(params, ss).real, r(params, pairs_q)

    def energy(w):
        z = (r(w, ss).real / p0).mean()
        return ((elements * r(w, pairs)).sum(-1) / p0).real.mean() / z

    def objective(w, beta):
        z = (r(w, ss).real / p0).mean()
        purity = (jnp.abs(r(w, pairs_q) / q0) ** 2).mean() / z**2
        return beta * energy(w) + jnp.log(purity)

    for beta in (0.0, 0.4):
        stats, grad = energy_and_grad(v, FreeEnergy(h, beta))
        assert abs(stats.mean.imag) > 1e-3
        # jax.grad of a real function of complex w is 2 ∂/∂w, conjugated.
        np.testing.assert_allclose(
            ravel_pytree(grad)[0],
            jax.grad(objective)(params, beta).conj() / 2,
            atol=1e-12,
        )

    def target(w):
        return 0.3**2 * (energy(w) + 5) ** 2 / 2 + objective(w, 0.0)

    _, grad = energy_and_grad(v, TargetEnergy(h, energy=-5.0, lamda=0.3))
    np.testing.assert_allclose(
        ravel_pytree(grad)[0], jax.grad(target)(params).conj() / 2, atol=1e-12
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
        _, grad = energy_and_grad(state, FreeEnergy(h, 0.4))
        np.testing.assert_allclose(
            grad["angle"], 0.4 * 6 * np.sin(2 * 0.37), atol=1e-12
        )


def test_annealed_entropy_matches_enumeration():
    """2 x 2 sites near the maximally mixed state, where S₂ is close to its bound."""
    v = make_driver(
        L=2,
        pattern="lines",
        encoder="graph",
        bond_dim=2,
        beta_r=0.4,
        initial_overlap=0.6,
        chains=16,
        samples=64,
        seed=3,
        lr=0.002,
    ).state
    exact = -jnp.log((jnp.abs(v.to_matrix()) ** 2).sum())
    estimate = annealed_entropy(v, bridges=256, chains=512, seed=0)
    assert estimate.error_of_mean < 0.05
    np.testing.assert_allclose(estimate.mean, exact, atol=4 * estimate.error_of_mean)
    v.chunk_size_entropy = 32
    v.sampler = v.sampler.replace(reset_chains=True)
    same = annealed_entropy(v, bridges=256, chains=512, seed=0)
    np.testing.assert_allclose(same.mean, estimate.mean, rtol=1e-12)


@pytest.mark.parametrize("total_sz", [None, 0])
def test_annealed_entropy_with_the_sampler_of_strings(total_sz):
    """The bridges are no product of chains, so other moves of the same kind take over."""
    hilbert = nk.hilbert.Spin(0.5, 4, total_sz=total_sz)
    graph = None if total_sz is None else nk.graph.Chain(4)
    v = MCMixedState(
        MetropolisStrings(nk.hilbert.DoubledHilbert(hilbert), graph=graph),
        MPDOOpen(hilbert, bond_dim=2, kernel_init=normal(0.4), log_mode=True),
        n_samples=64,
        seed=1,
    )
    exact = -jnp.log((jnp.abs(v.to_matrix()) ** 2).sum())
    estimate = annealed_entropy(v, bridges=128, chains=512, seed=0)
    assert estimate.error_of_mean < 0.05
    np.testing.assert_allclose(estimate.mean, exact, atol=4 * estimate.error_of_mean)


class _Ising(nn.Module):
    """Ising weights on both sides of a positive kernel of the Hamming distance.

    The kernel vanishes at distances above ``reach``.
    """

    coupling: float
    reach: int = 8

    @nn.compact
    def __call__(self, pairs):
        self.param("unused", lambda key: jnp.zeros(()))
        s, t = jnp.split(pairs, 2, axis=-1)
        bonds = sum((x * jnp.roll(x, 1, axis=-1)).sum(-1) for x in (s, t))
        distance = (s != t).sum(-1)
        values = self.coupling * bonds + jnp.log(0.6) * distance
        return jnp.where(distance <= self.reach, values, -jnp.inf)


@pytest.mark.parametrize("model", [_Ising(0.6), _Ising(0.1, reach=4)])
def test_annealed_entropy_of_slow_chains(model):
    """Chains that lag behind the ladder must not shift the entropy.

    With the strong coupling, pairs of opposite magnetization have to cross a
    barrier, which takes longer than the ladder. Pairs that start where the kernel
    vanishes count with weight zero.
    """
    hilbert = nk.hilbert.Spin(0.5, 8)
    q, p = renyi_samplers(hilbert, nk.graph.Chain(8))
    v = MCMixedState(q, model, sampler_diag=p, n_samples=64, seed=1)
    exact = -jnp.log((jnp.abs(v.to_matrix()) ** 2).sum())
    estimate = annealed_entropy(v, chains=1024, seed=0)
    assert estimate.error_of_mean < 0.03
    np.testing.assert_allclose(estimate.mean, exact, atol=4 * estimate.error_of_mean)


def test_raw_purity_error_covers_both_halves():
    """The error is the spread over independent batches, for any chunk size."""
    hilbert = nk.hilbert.Spin(0.5, 4)
    v = MCMixedStateRho(
        ExactSampler(nk.hilbert.DoubledHilbert(hilbert)),
        nn.Sequential((_Ising(0.3), jnp.exp)),
        sampler_diag=ExactSampler(hilbert),
        n_samples=16,
        n_samples_diag=256,
        seed=1,
    )
    reference = v.entropy()
    for chunk in (128, 48):
        v.chunk_size_entropy = chunk
        for new, old in zip(v.entropy(), reference):
            np.testing.assert_allclose(new.mean, old.mean, rtol=1e-12)
            np.testing.assert_allclose(new.error_of_mean, old.error_of_mean, rtol=1e-9)
            np.testing.assert_allclose(new.variance, old.variance, rtol=1e-9)
    means, errors = [], []
    for _ in range(200):
        v.reset()
        purity = v.purity()
        means.append(purity.mean)
        errors.append(purity.error_of_mean)
    ratio = np.std(means, ddof=1) / np.sqrt(np.mean(np.square(errors)))
    np.testing.assert_allclose(ratio, 1, atol=0.2)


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
