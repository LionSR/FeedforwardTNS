"""Check dψ/ψ analytically."""

from functools import partial

import jax
import jax.numpy as jnp
import netket as nk
import numpy as np
import pytest

import netketx as nkx
from netketx import jax as raw


@pytest.mark.parametrize(
    ("param", "phase"), [(0.8, 1.0), (0.8, 1.0 + 0.7j), (0.8 + 0.2j, 1.0 + 0.7j)]
)
@pytest.mark.parametrize("conjugate", [False, True])
def test_raw_pullback(param, phase, conjugate):
    x = jnp.array([-2.0, -1.0, 1.0, 2.0, 3.0, 4.0])
    w = jnp.asarray(param)
    cotangent = x + 0.3j

    def psi(w, x):
        return 0.3 + phase * w * x

    expected = (cotangent * phase * x / psi(w, x)).sum()
    if conjugate:
        expected = expected.conj()

    # Compiled functions can return both kinds of pullbacks.
    @jax.jit
    def linearize(w):
        return raw.vjp(
            lambda w: (psi(w, x), w**2), w, has_aux=True, conjugate=conjugate
        )

    value, pull, aux = linearize(w)
    np.testing.assert_allclose(value, psi(w, x))
    np.testing.assert_allclose(aux, w**2)
    np.testing.assert_allclose(pull(cotangent)[0], expected, atol=1e-12)
    for forward in [True, False]:
        chunked = partial(
            raw.vjp_chunked,
            psi,
            chunk_size=4,
            chunk_argnums=1,
            nondiff_argnums=1,
            return_forward=forward,
            conjugate=conjugate,
        )
        result = jax.jit(chunked)(w, x)(cotangent)
        if forward:
            y, result = result
            np.testing.assert_allclose(y, value)
        np.testing.assert_allclose(result[0], expected, atol=1e-12)


@pytest.mark.parametrize("mode", ["real", "complex", "holomorphic"])
@pytest.mark.parametrize("dense", [True, False])
def test_raw_jacobian(mode, dense):
    x = jnp.array([[-2.0], [-1.0], [1.0], [3.0]])
    phase = 1 if mode == "real" else 1 + 0.3j
    w = jnp.asarray(0.7 + 0.4j if mode == "holomorphic" else 0.7)

    def apply(variables, x):
        return 0.25 + variables["params"]["w"] * x[:, 0] * phase

    params = {"w": w}
    expected = x[:, 0] * phase / apply({"params": params}, x)
    if mode == "complex":
        expected = jnp.stack([expected.real, expected.imag], axis=1)
    for pdf in [None, jnp.array([0.1, 0.2, 0.3, 0.4])]:
        actual = raw.jacobian(
            apply, params, x, mode=mode, center=True, chunk_size=2, pdf=pdf, dense=dense
        )
        actual = actual[..., 0] if dense else actual["w"]
        weight = jnp.full(4, 0.25) if pdf is None else pdf
        avg = jnp.tensordot(weight, expected, axes=1)
        target = (expected - avg) * jnp.sqrt(weight).reshape(
            (4,) + (1,) * (expected.ndim - 1)
        )
        np.testing.assert_allclose(actual, target, atol=1e-12)


def test_raw_metrics_match_netket():
    """The metrics of ψ are NetKet's metrics of log ψ on the same samples."""
    hi = nk.hilbert.Spin(0.5, N=4)
    options = dict(n_samples=32, seed=1, sampler_seed=2)
    psi, log = (
        state(
            sampler.MetropolisLocal(hi, n_chains=8),
            nkx.models.MPSOpen(hi, 2, log_mode=log_mode),
            **options,
        )
        for state, sampler, log_mode in (
            (nkx.vqs.MCStatePsi, nkx.sampler, False),
            (nk.vqs.MCState, nk.sampler, True),
        )
    )
    for name in ("QGTJacobianDense", "QGTJacobianPyTree", "QGTOnTheFly"):
        actual, expected = (
            getattr(optimizer.qgt, name)(diag_shift=0.1)(state).to_dense()
            for optimizer, state in ((nkx.optimizer, psi), (nk.optimizer, log))
        )
        np.testing.assert_allclose(actual, expected, atol=1e-12)
    gradient = jax.tree.map(jnp.ones_like, psi.parameters)
    actual, expected = (
        optimizer.SR(diag_shift=0.1)(state, gradient, 0)
        for optimizer, state in ((nkx.optimizer, psi), (nk.optimizer, log))
    )
    jax.tree.map(
        lambda a, b: np.testing.assert_allclose(a, b, atol=1e-9), actual, expected
    )
