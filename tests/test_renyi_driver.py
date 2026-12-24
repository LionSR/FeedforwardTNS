"""Objectives of the density-operator driver, and the operators its force accepts."""

import jax
import netket as nk
import numpy as np
import pytest
from flax import serialization

import netketx as nkx
from examples.spin_sbs.ising import make_driver, system
from netketx.driver.objectives import (
    Energy,
    FreeEnergy,
    NegativeEntropy,
    TargetEnergy,
)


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


def make(objective, **options):
    return nkx.VMC_Renyi(
        system(2)[-1],
        nk.optimizer.Sgd(learning_rate=0.01),
        objective,
        variational_state=make_state(),
        **options,
    )


@pytest.mark.parametrize(
    ("objective", "loss"),
    [
        (Energy(), lambda e, s: e),
        (NegativeEntropy(), lambda e, s: -s),
        (FreeEnergy(0.4), lambda e, s: 0.4 * e - s),
        (TargetEnergy(0.3, -5.0), lambda e, s: 0.3**2 * (e + 5) ** 2 / 2 - s),
    ],
    ids=lambda x: type(x).__name__,
)
def test_monitored_loss(objective, loss):
    log = nk.logging.RuntimeLog()
    make(objective, monitor=True).run(2, out=log, show_progress=False)
    mean = {
        k: np.real(np.asarray(getattr(v, "Mean", v)))
        for k, v in log.data.items()
        if k in ("Loss", "Energy", "Entropy")
    }
    if isinstance(objective, NegativeEntropy):
        assert "Energy" not in mean
    # The energies are real for the sampled real kernel.
    values = [np.asarray(x) for x in (mean.get("Energy", 0.0), mean["Entropy"])]
    np.testing.assert_allclose(mean["Loss"], loss(*values), atol=1e-12)


def test_checkpoint_with_the_former_fields():
    driver = make(FreeEnergy(0.4))
    driver.run(1, show_progress=False)
    saved = serialization.to_state_dict(driver) | dict(_multiplier=0.4, _Etarget=None)
    restored = serialization.from_state_dict(make(FreeEnergy(0.4)), saved)
    assert restored.step_count == 1
    assert restored.objective == FreeEnergy(0.4)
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
    energy, grad = state.free_energy_and_grad(jax_op, 0.4)
    reference, expected = state.free_energy_and_grad(numba_op, 0.4)
    np.testing.assert_allclose(energy.mean, reference.mean, atol=1e-12)
    jax.tree.map(
        lambda a, b: np.testing.assert_allclose(a, b, atol=1e-12), grad, expected
    )
