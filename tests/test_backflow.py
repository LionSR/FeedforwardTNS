import jax
import jax.numpy as jnp
import netket as nk
import numpy as np
import pytest

from netketx.models import BackflowSBS, DenseFeatures, GraphFeatures, strings
from netketx.sampler import renyi_samplers


@pytest.mark.parametrize("closed", [True, False])
@pytest.mark.parametrize(
    "encoder", [None, DenseFeatures(), GraphFeatures(((0, 1), (1, 2), (2, 3)))]
)
def test_kernel_on_random_pairs(encoder, closed):
    hi = nk.hilbert.Spin(0.5, N=4)
    x, y = hi.random_state(jax.random.key(42), size=(2, 5))
    model = BackflowSBS(
        hi,
        strings((2, 2)),
        2,
        encoder,
        kraus_dim=2,
        closed=closed,
        param_dtype=jnp.complex128,
    )
    pair = lambda x, y: jnp.concatenate((x, y), axis=-1)
    variables = model.init(jax.random.key(0), pair(x, y))
    K = lambda x, y: np.exp(model.apply(variables, pair(x, y)))
    xy, xx, yy = K(x, y), K(x, x), K(y, y)
    np.testing.assert_allclose(xy, K(y, x).conj(), atol=1e-10)
    assert np.all(xx.real > 0)
    assert np.allclose(xx.imag, 0)
    assert np.all(abs(xy) ** 2 <= (xx * yy).real + 1e-10)
    if encoder is not None:
        bare = BackflowSBS(
            hi,
            strings((2, 2)),
            2,
            None,
            kraus_dim=2,
            closed=closed,
            param_dtype=jnp.complex128,
        )
        assert not np.allclose(
            bare.apply(variables, pair(x, x)), model.apply(variables, pair(x, x))
        )


def test_products_in_full_precision():
    """A GPU rounds float32 products to three digits by default, also those of the derivative."""
    hi, x = nk.hilbert.Spin(0.5, N=9), jnp.ones((2, 18), jnp.float32)
    encoder = DenseFeatures(param_dtype=jnp.float32)
    model = BackflowSBS(
        hi, strings((3, 3)), 2, encoder, kraus_dim=2, param_dtype=jnp.float32
    )
    params = model.init(jax.random.key(0), x)
    gradient = jax.grad(lambda params: model.apply(params, x).real.sum())
    program = str(jax.make_jaxpr(gradient)(params))
    full = "precision=(Precision.HIGHEST, Precision.HIGHEST)"
    assert program.count("dot_general[") == program.count(full) > 0


def test_backflow_vmc():
    g = nk.graph.Square(3, pbc=False)
    hi = nk.hilbert.Spin(0.5, N=9)
    model = BackflowSBS(
        hi, strings((3, 3)), 2, GraphFeatures(tuple(map(tuple, g.edges())))
    )
    vs = nk.vqs.MCState(
        nk.sampler.MetropolisLocal(hi, n_chains=8), model, n_samples=32, seed=41
    )
    driver = nk.driver.VMC(
        nk.operator.Ising(hi, g, h=3, J=-1),
        nk.optimizer.Sgd(1e-4),
        variational_state=vs,
    )
    old = vs.parameters["projection"]
    driver.run(n_iter=1, show_progress=False)
    assert np.isfinite(driver.energy.mean)
    assert np.isfinite(vs.parameters["projection"]).all()
    assert not np.array_equal(old, vs.parameters["projection"])


def test_backflow_mixed_sampling():
    g = nk.graph.Square(3, pbc=False)
    hi = nk.hilbert.Spin(0.5, N=9)
    model = BackflowSBS(hi, strings((3, 3)), 2, DenseFeatures(), kraus_dim=2)
    q, p = renyi_samplers(hi, g, n_chains=8)
    vs = nk.vqs.MCMixedState(q, model, sampler_diag=p, n_samples=32, seed=5)
    assert np.isfinite(vs.log_value(vs.samples.reshape(-1, 18))).all()
    assert np.isfinite(vs.diagonal.log_value(vs.diagonal.samples.reshape(-1, 9))).all()


def test_initial_overlap():
    """Flipping one spin costs the overlap once per visit of the site."""
    hi = nk.hilbert.Spin(0.5, N=9)
    s = hi.random_state(jax.random.key(50), size=8)
    flipped = s.at[:, 4].multiply(-1)
    pairs, same = jnp.concatenate([s, flipped], -1), jnp.concatenate([s, s], -1)
    model = BackflowSBS(hi, strings((3, 3)), 2, kraus_dim=2, initial_overlap=0.6)
    zero = jax.tree.map(jnp.zeros_like, model.init(jax.random.key(5), pairs))
    ratio = jnp.exp(model.apply(zero, pairs) - model.apply(zero, same))
    np.testing.assert_allclose(ratio, 0.6**2, atol=1e-12)
    with pytest.raises(ValueError, match="initial overlap"):
        model.clone(initial_overlap=1.1).init(jax.random.key(5), pairs)


@pytest.mark.parametrize(
    "encoder",
    [
        DenseFeatures(param_dtype=jnp.complex128),
        GraphFeatures(((0, 1), (1, 2), (2, 3)), param_dtype=jnp.complex128),
    ],
)
def test_complex_encoder(encoder):
    hi = nk.hilbert.Spin(0.5, N=4)
    x = hi.random_state(jax.random.key(42), size=5)
    model = BackflowSBS(hi, strings((2, 2)), 2, encoder, param_dtype=jnp.complex128)
    params = model.init(jax.random.key(3), x)["params"]
    assert all(p.dtype == jnp.complex128 for p in jax.tree.leaves(params))

    def loss(params):
        return model.apply({"params": params}, x).imag.sum()

    grad = jax.jit(jax.grad(loss))(params)
    assert all(np.isfinite(p).all() for p in jax.tree.leaves(grad))
    assert any(np.any(p.imag) for p in jax.tree.leaves(grad["encoder"]))
