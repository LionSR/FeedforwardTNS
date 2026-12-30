"""Observables of density operators, their driver and the operators they accept."""

import jax
import netket as nk
import numpy as np
import pytest
from flax import serialization

import netketx as nkx
from netketx import experiment as x
from netketx.driver.renyi_sr import _contrasts, _pairs_within
from netketx.observable import FreeEnergy, RenyiEntropy, TargetEnergy


@pytest.fixture
def state(ising_density_operator):
    return ising_density_operator(chains=4, samples=16)[0]


@pytest.fixture
def ham():
    return x.Ising(L=2, dim=2, J=-1, h=3).build()[0]


def driver(observable, state):
    return nkx.VMC_Renyi(
        observable, nk.optimizer.Sgd(learning_rate=0.01), variational_state=state
    )


@pytest.mark.parametrize(
    ("observable", "value"),
    [
        (lambda h: h, lambda e, s: e),
        (lambda h: RenyiEntropy(h.hilbert), lambda e, s: s),
        (lambda h: FreeEnergy(h, 0.4), lambda e, s: 0.4 * e - s),
        (lambda h: TargetEnergy(h, -5.0, 0.3), lambda e, s: 0.3**2 * (e + 5) ** 2 / 2 - s),
    ],
    ids=["Hamiltonian", "RenyiEntropy", "FreeEnergy", "TargetEnergy"],
)  # fmt: skip
def test_expect_and_grad(observable, value, ham, state):
    observable = observable(ham)
    energy, entropy = state.expect(ham).mean, state.entropy()[0].mean
    stats, grad = state.expect_and_grad(observable)
    for mean in (stats.mean, state.expect(observable).mean):
        np.testing.assert_allclose(mean, value(energy, entropy), atol=1e-12)
    if isinstance(observable, RenyiEntropy):
        expected = jax.tree.map(lambda g: -g, state.grad(FreeEnergy(ham, 0)))
    else:
        _, expected = nkx.vqs.energy_and_grad(state, observable)
    # Two evaluations of a gradient on a GPU can differ by rounding errors.
    jax.tree.map(
        lambda a, b: np.testing.assert_allclose(a, b, rtol=1e-12, atol=1e-12),
        grad,
        expected,
    )


def test_log_of_the_energy_and_observables(ham, state):
    free_energy = FreeEnergy(ham, 0.4)
    obs = dict(Entropy=RenyiEntropy(ham.hilbert), FreeEnergy=free_energy)
    log = nk.logging.RuntimeLog()
    driver(free_energy, state).run(2, out=log, obs=obs, show_progress=False)
    energy, entropy, value = (
        np.real(log.data[key]["Mean"]) for key in ("Energy", "Entropy", "FreeEnergy")
    )
    np.testing.assert_allclose(value, 0.4 * energy - entropy, atol=1e-12)


def test_minimizing_the_entropy_logs_no_energy(state):
    entropy = RenyiEntropy(state.diagonal.hilbert)
    log = nk.logging.RuntimeLog()
    vmc = driver(entropy, state)
    vmc.run(1, out=log, obs=dict(Entropy=entropy), show_progress=False)
    assert "Entropy" in log.data
    assert "Energy" not in log.data
    assert vmc.energy is None


def test_another_hilbert_space_is_refused(state):
    larger, hi, _ = x.Ising(L=3, dim=2).build()
    with pytest.raises(TypeError, match="acts on"):
        driver(larger, state)
    with pytest.raises(NotImplementedError, match="hilbert spaces"):
        state.expect(RenyiEntropy(hi))


def test_gradient_of_a_non_hermitian_operator_is_refused(ham, state):
    with pytest.raises(ValueError, match="Hermitian"):
        state.expect_and_grad(nk.operator.spin.sigmap(ham.hilbert, 0))


def test_checkpoint_with_the_former_fields(ham, ising_density_operator):
    observable = FreeEnergy(ham, 0.4)
    old, new = (
        driver(observable, ising_density_operator(chains=4, samples=16)[0])
        for _ in range(2)
    )
    old.run(1, show_progress=False)
    saved = serialization.to_state_dict(old) | dict(_multiplier=0.4, _Etarget=None)
    restored = serialization.from_state_dict(new, saved)
    assert restored.step_count == 1
    assert restored.observable is observable
    jax.tree.map(
        np.testing.assert_array_equal, restored.state.parameters, old.state.parameters
    )


@pytest.mark.skipif(
    jax.device_count() > 1, reason="NetKet shards the samples of JAX operators only."
)
@pytest.mark.parametrize("chunk", [None, 4])
def test_force_of_numba_and_jax_operators(chunk, ham, state):
    state.chunk_size_grad = chunk
    numba_op = nk.operator.IsingNumba(
        ham.hilbert, nk.graph.Square(2, pbc=False), J=-1, h=3.0
    )
    energy, grad = state.expect_and_grad(FreeEnergy(ham, 0.4))
    reference, expected = state.expect_and_grad(FreeEnergy(numba_op, 0.4))
    np.testing.assert_allclose(energy.mean, reference.mean, atol=1e-12)
    jax.tree.map(
        lambda a, b: np.testing.assert_allclose(a, b, atol=1e-12), grad, expected
    )


def test_pairs_of_the_metric_stay_within_a_sector():
    sectors = np.random.default_rng(0).integers(-2, 3, 64)
    left, right = _pairs_within(sectors)
    np.testing.assert_array_equal(sectors[left], sectors[right])
    assert len(left) == 32
    # At most five sectors leave a sample out, so two pairs are repeated at most.
    assert len(np.unique(left)) >= 30
    assert not set(left) & set(right)


def test_a_huge_row_of_the_metric_leaves_the_update_accurate():
    n, p, shift = 32, 100, 0.1
    rng = np.random.default_rng(0)
    rows, force = rng.normal(size=(n, p)), rng.normal(size=p)
    rows[5] *= 1e9
    x = (rows - rows.mean(axis=0)) / np.sqrt(n)
    h = np.asarray(_contrasts(jax.numpy.asarray(x)))
    y = np.linalg.solve(h @ h.T + shift * np.eye(n - 1), h @ force)
    update = (force - h.T @ y) / shift
    # An infinite row only removes its direction from the metric of the other rows.
    e = rows[5] / np.linalg.norm(rows[5])
    others = np.delete(rows, 5, axis=0)
    others = (others - others.mean(axis=0)) / np.sqrt(n)
    others = others - np.outer(others @ e, e)
    expected = np.linalg.solve(
        others.T @ others + shift * np.eye(p), force - (force @ e) * e
    )
    np.testing.assert_allclose(update, expected, atol=1e-5)
