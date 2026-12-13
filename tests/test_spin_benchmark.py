"""Stochastic checks for the quickstart and its optional thermal initialization."""

import jax
import jax.numpy as jnp
import netket as nk
import numpy as np
import pytest

from netketx.models import BackflowSBS, strings
from examples.spin_sbs.study import summarize, measure
from examples.spin_sbs import make_driver


def test_chain_error():
    summary = summarize([[1, 1, 1], [3, 3, 3]])
    assert summary == {"mean": 2.0, "se": 1.0}
    with pytest.raises(ValueError):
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
    with pytest.raises(ValueError):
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


def test_public_imports():
    import netketx as nkx

    assert callable(nkx.optimizer.SR) and callable(nkx.utils.get_dtype)
