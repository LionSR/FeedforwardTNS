"""Direct sampling of open chains against the full distribution."""

import jax
import jax.numpy as jnp
import netket as nk
import numpy as np
import pytest
from msgspec.structs import replace

import netketx.experiment as x
from netketx import models
from netketx.sampler import DirectSampler

CASES = ["pure", "density", "diagonal"]


def _model(case, L, dtype=complex, spin=0.5, **kwargs):
    hilbert = nk.hilbert.Spin(spin, L)
    cls = models.MPSOpen if case == "pure" else models.MPDOOpen
    init = jax.nn.initializers.normal(0.7)
    model = cls(
        hilbert, 3, param_dtype=dtype, kernel_init=init, log_mode=True, **kwargs
    )
    size = L if case == "pure" else 2 * L
    x0 = jnp.full((1, size), hilbert.local_states[0])
    return model, model.init(jax.random.key(3), x0)


def _probabilities(case, model, variables, sampler):
    """Unnormalized probabilities of all states of the sampler's Hilbert space."""
    states = sampler.hilbert.all_states()
    if case == "diagonal":
        states = np.concatenate((states, states), axis=-1)
    values = np.exp(np.asarray(model.apply(variables, states)))
    return values.real if case == "diagonal" else np.abs(values) ** 2


@pytest.mark.parametrize("dtype", [float, complex])
@pytest.mark.parametrize("case", CASES)
@pytest.mark.parametrize(("L", "spin"), [(2, 0.5), (4, 0.5), (3, 1)])
def test_distribution_and_norm(case, L, spin, dtype):
    model, variables = _model(case, L, dtype, spin)
    sampler = DirectSampler(model, diagonal=case == "diagonal", n_chains=4)
    p = _probabilities(case, model, variables, sampler)
    np.testing.assert_allclose(sampler.log_norm(variables), np.log(p.sum()), rtol=1e-10)

    p = p / p.sum()
    state = sampler.init_state(model, variables, seed=1)
    samples, new = sampler.sample(model, variables, state=state, chain_length=10_000)
    assert samples.shape == (4, 10_000, sampler.hilbert.size)
    numbers = sampler.hilbert.states_to_numbers(samples.reshape(-1, samples.shape[-1]))
    counts = np.bincount(numbers, minlength=len(p))
    # Pearson's statistic over the states that are expected often enough.
    expected = p * counts.sum()
    often = expected > 5
    chi2 = ((counts - expected)[often] ** 2 / expected[often]).sum()
    assert chi2 < often.sum() + 5 * np.sqrt(2 * often.sum())
    # The next batch is a new one.
    again, _ = sampler.sample(model, variables, state=new, chain_length=10_000)
    assert not np.array_equal(samples, again)


@pytest.mark.parametrize("case", CASES)
@pytest.mark.parametrize("dtype", [jnp.float32, jnp.float64])
def test_long_chains_stay_finite(case, dtype):
    model, variables = _model(case, 200, dtype)
    sampler = DirectSampler(model, diagonal=case == "diagonal", n_chains=8)
    assert np.isfinite(sampler.log_norm(variables))
    samples, _ = sampler.sample(
        model, variables, state=sampler.init_state(model, variables, 0), chain_length=8
    )
    assert set(np.unique(samples)) == {-1, 1}


def test_unsupported_models_are_refused():
    model, _ = _model("pure", 4)
    with pytest.raises(ValueError, match="diagonal"):
        DirectSampler(model, diagonal=True)
    with pytest.raises(TypeError, match="MPSOpen"):
        DirectSampler(models.MPSPeriodic(model.hilbert, 2, log_mode=True))
    with pytest.raises(ValueError, match="log amplitudes"):
        DirectSampler(models.MPSOpen(model.hilbert, 2))
    fixed = nk.hilbert.Spin(0.5, 4, total_sz=0)
    with pytest.raises(ValueError, match="unconstrained"):
        DirectSampler(models.MPSOpen(fixed, 2, log_mode=True))


@pytest.mark.parametrize(
    "changes",
    [
        dict(ansatz=x.DiagMPS()),
        dict(amplitudes="raw"),
        dict(problem=x.Ising(L=4, pbc=True)),
        dict(problem=x.Heisenberg(L=4, total_sz=0.0)),
    ],
)
def test_direct_rule_needs_an_open_unconstrained_chain(changes):
    with pytest.raises(ValueError, match="direct"):
        x.Experiment(sampling=x.Sampling(rule="direct"), **changes)


MIXED = dict(ansatz=x.MPDO(bond_dim=2), objective=x.Renyi(beta=0.5))


@pytest.mark.parametrize(
    "changes",
    [
        dict(ansatz=x.MPS(bond_dim=2)),
        dict(MIXED, optimizer=x.SR(lr=1e-2)),
        dict(MIXED, objective=x.ImaginaryTime(), start=x.Identity()),
    ],
)
def test_direct_rule_trains_resumes_and_evaluates(changes, tmp_path):
    e = x.Experiment(
        problem=x.Heisenberg(L=4),
        sampling=x.Sampling(rule="direct", chains=4, samples=64, diagonal_samples=64),
        steps=1,
        **changes,
    )
    x.train(e, root=tmp_path / "resumed")
    run = x.train(replace(e, steps=2), root=tmp_path / "resumed")
    whole = x.train(replace(e, steps=2), root=tmp_path / "whole")
    jax.tree.map(np.testing.assert_allclose, run.variables(), whole.variables())

    values = x.evaluate(run, samples=64, diagonal_samples=64)["values"]
    assert np.isfinite(values["Energy"]["Mean"])
    if e.ansatz.mixed:
        _, hi, _ = e.problem.build()
        pairs = nk.hilbert.DoubledHilbert(hi).all_states()
        ρ = np.exp(e.ansatz.module(e.problem, hi).apply(run.variables(), pairs))
        ρ = ρ.reshape(16, 16)
        purity = np.sum(np.abs(ρ) ** 2) / np.trace(ρ).real ** 2
        assert values["Purity"]["Mean"] == pytest.approx(purity)
        assert values["Entropy"]["Mean"] == pytest.approx(-np.log(purity))


@pytest.mark.parametrize("case", CASES)
def test_products_in_full_precision(case):
    """A GPU rounds float32 products to three digits by default."""
    model, variables = _model(case, 5, jnp.float32)
    sampler = DirectSampler(model, diagonal=case == "diagonal")
    state = sampler.init_state(model, variables, seed=1)

    def run(variables):
        samples, _ = sampler.sample(model, variables, state=state)
        return samples, sampler.log_norm(variables)

    program = str(jax.make_jaxpr(run)(variables))
    full = "precision=(Precision.HIGHEST, Precision.HIGHEST)"
    assert program.count("dot_general[") == program.count(full) > 0
