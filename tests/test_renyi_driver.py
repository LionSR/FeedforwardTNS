"""Observables of density operators, their driver and the operators they accept."""

import jax
import netket as nk
import numpy as np
import pytest
from flax import serialization

import netketx as nkx
from examples.spin_sbs.ising import make_driver, system
from netketx.observable import FreeEnergy, RenyiEntropy, TargetEnergy


def make_state():
    return make_driver(
        L=2,
        pattern="lines",
        encoder="bare",
        bond_dim=2,
        beta_r=0.4,
        initial_overlap=0.6,
        chains=4,
        samples=16,
        seed=3,
        lr=0.002,
    ).state


def make(observable):
    return nkx.VMC_Renyi(
        observable, nk.optimizer.Sgd(learning_rate=0.01), variational_state=make_state()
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
def test_expect_and_grad(observable, value):
    ham, state = system(2)[-1], make_state()
    observable = observable(ham)
    energy, entropy = state.expect(ham).mean, state.entropy()[0].mean
    stats, grad = state.expect_and_grad(observable)
    for mean in (stats.mean, state.expect(observable).mean):
        np.testing.assert_allclose(mean, value(energy, entropy), atol=1e-12)
    if isinstance(observable, RenyiEntropy):
        expected = jax.tree.map(lambda g: -g, state.grad(FreeEnergy(ham, 0)))
    else:
        _, expected = nkx.vqs.energy_and_grad(state, observable)
    jax.tree.map(np.testing.assert_array_equal, grad, expected)


def test_log_of_the_energy_and_observables():
    ham = system(2)[-1]
    free_energy = FreeEnergy(ham, 0.4)
    obs = dict(Entropy=RenyiEntropy(ham.hilbert), FreeEnergy=free_energy)
    log = nk.logging.RuntimeLog()
    make(free_energy).run(2, out=log, obs=obs, show_progress=False)
    energy, entropy, value = (
        np.real(log.data[key]["Mean"]) for key in ("Energy", "Entropy", "FreeEnergy")
    )
    np.testing.assert_allclose(value, 0.4 * energy - entropy, atol=1e-12)


def test_minimizing_the_entropy_logs_no_energy():
    entropy = RenyiEntropy(system(2)[1])
    log = nk.logging.RuntimeLog()
    driver = make(entropy)
    driver.run(1, out=log, obs=dict(Entropy=entropy), show_progress=False)
    assert "Entropy" in log.data
    assert "Energy" not in log.data
    assert driver.energy is None


def test_another_hilbert_space_is_refused():
    ham = system(3)[-1]
    with pytest.raises(TypeError, match="acts on"):
        make(ham)
    with pytest.raises(NotImplementedError, match="hilbert spaces"):
        make_state().expect(RenyiEntropy(ham.hilbert))


def test_gradient_of_a_non_hermitian_operator_is_refused():
    hilbert = system(2)[1]
    with pytest.raises(ValueError, match="Hermitian"):
        make_state().expect_and_grad(nk.operator.spin.sigmap(hilbert, 0))


def test_checkpoint_with_the_former_fields():
    observable = FreeEnergy(system(2)[-1], 0.4)
    driver = make(observable)
    driver.run(1, show_progress=False)
    saved = serialization.to_state_dict(driver) | dict(_multiplier=0.4, _Etarget=None)
    restored = serialization.from_state_dict(make(observable), saved)
    assert restored.step_count == 1
    assert restored.observable is observable
    jax.tree.map(
        np.testing.assert_array_equal,
        restored.state.parameters,
        driver.state.parameters,
    )


@pytest.mark.skipif(
    jax.device_count() > 1, reason="NetKet shards the samples of JAX operators only."
)
@pytest.mark.parametrize("chunk", [None, 4])
def test_force_of_numba_and_jax_operators(chunk):
    state = make_state()
    state.chunk_size_grad = chunk
    graph, hi, _ = system(2)
    jax_op = nk.operator.IsingJax(hi, graph, J=-1, h=3.0)
    numba_op = nk.operator.IsingNumba(hi, graph, J=-1, h=3.0)
    energy, grad = state.expect_and_grad(FreeEnergy(jax_op, 0.4))
    reference, expected = state.expect_and_grad(FreeEnergy(numba_op, 0.4))
    np.testing.assert_allclose(energy.mean, reference.mean, atol=1e-12)
    jax.tree.map(
        lambda a, b: np.testing.assert_allclose(a, b, atol=1e-12), grad, expected
    )
