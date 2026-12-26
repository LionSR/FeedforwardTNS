"""Stochastic checks for the quickstart and its optional thermal initialization."""

import jax
import jax.numpy as jnp
import netket as nk
import numpy as np
import pytest

from examples.spin_sbs import make_driver
from examples.spin_sbs.study import measure, summarize
from netketx.models import BackflowSBS, strings


def test_chain_error():
    summary = summarize([[1, 1, 1], [3, 3, 3]])
    assert summary == {"mean": 2.0, "se": 1.0}
    with pytest.raises(ValueError, match="multiple chains"):
        summarize([[1, 2]])


def test_thermal_overlap():
    hi = nk.hilbert.Spin(0.5, N=9)
    x = hi.random_state(jax.random.key(50), size=8)
    y = x.at[:, 4].multiply(-1)
    z = jnp.concatenate([x, y], axis=-1)
    model = BackflowSBS(hi, strings((3, 3)), 2, kraus_dim=2, initial_overlap=0.6)
    zero = jax.tree.map(jnp.zeros_like, model.init(jax.random.key(5), z))
    ratio = jnp.exp(
        model.apply(zero, z) - model.apply(zero, jnp.concatenate([x, x], -1))
    )
    np.testing.assert_allclose(ratio, 0.6**2, atol=1e-12)
    with pytest.raises(ValueError, match="initial overlap"):
        model.clone(initial_overlap=1.1).init(jax.random.key(5), z)


@pytest.mark.parametrize("beta_r", [None, 0.4])
def test_frozen_probe(beta_r):
    driver = make_driver(
        L=3,
        pattern="lines",
        encoder="bare",
        bond_dim=2,
        beta_r=beta_r,
        chains=8,
        samples=32,
        seed=3,
        lr=1e-4,
        initial_overlap=0.6 if beta_r else 0.0,
    )
    s = driver.state
    original = s.sampler_state
    m = measure(s, seed=105, n_samples=128, L=3, discard=8)
    assert s.sampler_state is original
    assert np.isclose(
        m["energy"]["mean"], -12 / 9 * m["zz"]["mean"] - 3 * m["mx"]["mean"]
    )
    if beta_r:
        assert 0 < m["q_offdiag"] < 1
    else:
        assert m["variance_per_site"] >= 0


def test_even_ground_state_projection():
    state = make_driver(
        L=2,
        pattern="lines",
        encoder="bare",
        bond_dim=2,
        beta_r=None,
        chains=8,
        samples=32,
        seed=3,
        lr=1e-4,
    ).state
    even = nk.symmetry.spin_flip_representation(state.hilbert).project(
        state, label="+1"
    )
    samples = state.hilbert.random_state(jax.random.key(42), size=8)
    np.testing.assert_allclose(
        jnp.exp(even.log_value(samples)), jnp.exp(even.log_value(-samples)), atol=1e-12
    )


@pytest.mark.parametrize("beta_r", [None, 0.4])
def test_native_diagnostics(beta_r, tmp_path):
    import json

    from examples.spin_sbs import experiment

    prefix = tmp_path / "vmc"
    row = experiment(
        L=2,
        encoder="bare",
        beta_r=beta_r,
        steps=2,
        chains=8,
        samples=64,
        validation=256,
        diagnostics=True,
        log_prefix=prefix,
        auto_chunk=beta_r is None,
    )
    assert row["wallclock_s"][0] == 0 <= row["wallclock_s"][1]
    log = json.loads(prefix.with_suffix(".log").read_text())
    assert {"Energy", "acceptance", "wallclock"} <= log.keys()
    diag = row["diagnostics"]
    if beta_r is None:
        assert {
            "psi_z0",
            "adaptive_energy_per_site",
            "variance",
            "vscore",
        } == diag.keys()
        assert np.isfinite(diag["vscore"]["mean"])
        assert diag["vscore"]["se"] >= 0
    else:
        assert "acceptance_diag" in log
        assert {"P_z0", "Q_z0_z0prime"} == diag.keys()
    json.dumps(row, allow_nan=False)
