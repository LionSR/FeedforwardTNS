"""identity_start and enlarge against the models they act on, on small lattices."""

from functools import partial

import jax
import jax.numpy as jnp
import netket as nk
import numpy as np
import pytest

import netketx as nkx
from netketx.models import surgery
from netketx.models.surgery import enlarge, identity_start

jax.config.update("jax_enable_x64", True)

M = nkx.models
K = 2
BATCH = 16
CHAIN, SQUARE, PEPS = 4, 9, 16
"""Sites: an open chain, a 3 x 3 square for strings, 4 x 4 for the PEPS contraction."""


def hilbert(n_sites):
    return nk.hilbert.Spin(0.5, n_sites)


def configurations(n_sites, mixed, seed=0):
    """Random s, or random (s, s') concatenated to 2N entries."""
    x = hilbert(n_sites).random_state(jax.random.key(seed), (BATCH, 1 + mixed))
    return x.reshape(BATCH, -1)


def initial_params(model, n_sites, mixed, seed=1):
    x = configurations(n_sites, mixed)
    return jax.jit(model.init)(jax.random.key(seed), x)["params"]


def random_params(model, n_sites, mixed, seed=1):
    """Initial parameters perturbed far from the reference point of the tensors."""
    params = initial_params(model, n_sites, mixed, seed)
    noise = np.random.default_rng(seed)
    return jax.tree.map(lambda p: p + 0.3 * noise.normal(size=p.shape), params)


def mps(hi, D, pbc):
    return (M.MPSPeriodic if pbc else M.MPSOpen)(hilbert=hi, bond_dim=D, log_mode=True)


def mpdo(hi, D, pbc):
    cls = M.MPDOPeriodic if pbc else M.MPDOOpen
    return cls(hilbert=hi, bond_dim=D, kraus_dim=K, log_mode=True)


def snake_sbs(hi, D, pbc):
    return M.SnakeSBS(hilbert=hi, bond_dim=D, num_strings=2, pbc=pbc, log_mode=True)


def snake_sbdo(hi, D, pbc):
    return M.SnakeSBDO(
        hilbert=hi, bond_dim=D, kraus_dim=K, num_strings=2, pbc=pbc, log_mode=True
    )


def lifted_sbs(hi, D, pbc):
    return M.Lifted2DSBS(hilbert=hi, bond_dim=D, pbc=pbc, log_mode=True)


def lifted_sbdo(hi, D, pbc):
    return M.Lifted2DSBDO(hilbert=hi, bond_dim=D, kraus_dim=K, pbc=pbc, log_mode=True)


def lines_sbs(hi, D, pbc):
    return M.Lines2DSBS(hilbert=hi, bond_dim=D, pbc=pbc, log_mode=True)


def lines_sbdo(hi, D, pbc):
    return M.Lines2DSBDO(hilbert=hi, bond_dim=D, kraus_dim=K, pbc=pbc, log_mode=True)


def backflow(hi, D, pbc, *, encoder, kraus_dim=None, overlap=0.0):
    side = int(np.sqrt(hi.size))
    paths = tuple(
        path
        for pattern in ("lines", "diagonals", "snakes")
        for path in M.strings((side, side), pattern)
    )
    edges = tuple(map(tuple, nk.graph.Square(side, pbc=False).edges()))
    features = {
        "none": None,
        "dense": M.DenseFeatures(features=2),
        "graph": M.GraphFeatures(edges, features=2),
    }[encoder]
    return M.BackflowSBS(
        hi, paths, D, features, kraus_dim=kraus_dim, initial_overlap=overlap
    )


def rbm(hi, alpha, pbc, *, bias=True):
    return M.RBM(
        alpha=alpha, use_visible_bias=bias, use_hidden_bias=bias, log_mode=True
    )


def ndm(hi, alpha, pbc, *, bias=True):
    return M.NDM(
        alpha=alpha,
        beta=alpha,
        use_visible_bias=bias,
        use_hidden_bias=bias,
        use_ancilla_bias=bias,
        log_mode=True,
    )


def peps(hi, D, pbc, *, exact):
    # c = 2 caps the boundary at 2 D = D^2 for D = 2: the small model is not
    # truncated, so neither is the zero-padded large one (its rank is that
    # of the small one).
    return (M.PEPSOpenExact if exact else partial(M.PEPSOpen, c=2))(
        hilbert=hi, bond_dim=D, log_mode=True
    )


def pepdo(hi, D, pbc, *, exact, c=4):
    # For enlarge, c = 4 keeps the boundary of the D = 2 model at D^4 = 16
    # untruncated, so the embedding has to be exact (see peps).
    cls = M.PEPDOOpenExact if exact else partial(M.PEPDOOpen, c=c)
    return cls(hilbert=hi, bond_dim=D, kraus_dim=K, log_mode=True)


def case(model, make, n_sites, *, mixed, pbc=False, sizes=(2, 3), **kwargs):
    label = f"{model}-{'pbc' if pbc else 'obc'}" + "".join(f"-{k}" for k in kwargs)
    return pytest.param(model, make, n_sites, mixed, pbc, sizes, kwargs, id=label)


ENLARGE = [
    case("RBM", rbm, CHAIN, mixed=False, sizes=(1, 2)),
    case(
        "RBM",
        partial(rbm, bias=False),
        CHAIN,
        mixed=False,
        sizes=(1, 2),
        use_visible_bias=False,
        use_hidden_bias=False,
    ),
    *(case("MPS", mps, CHAIN, mixed=False, pbc=pbc) for pbc in (False, True)),
    *(
        case("SnakeSBS", snake_sbs, SQUARE, mixed=False, pbc=pbc, num_strings=2)
        for pbc in (False, True)
    ),
    *(
        case("LiftedSBS", lifted_sbs, SQUARE, mixed=False, pbc=pbc)
        for pbc in (False, True)
    ),
    *(
        case("LinesSBS", lines_sbs, SQUARE, mixed=False, pbc=pbc)
        for pbc in (False, True)
    ),
    *(
        case("BackflowSBS", partial(backflow, encoder=encoder), SQUARE, mixed=False)
        for encoder in ("none", "dense", "graph")
    ),
    case("PEPS", partial(peps, exact=False), PEPS, mixed=False),
    case("PEPSExact", partial(peps, exact=True), PEPS, mixed=False),
    case("NDM", ndm, CHAIN, mixed=True, sizes=(1, 2)),
    case(
        "NDM",
        partial(ndm, bias=False),
        CHAIN,
        mixed=True,
        sizes=(1, 2),
        use_visible_bias=False,
        use_hidden_bias=False,
        use_ancilla_bias=False,
    ),
    *(case("MPDO", mpdo, CHAIN, mixed=True, pbc=pbc) for pbc in (False, True)),
    *(
        case("SnakeSBDO", snake_sbdo, SQUARE, mixed=True, pbc=pbc, num_strings=2)
        for pbc in (False, True)
    ),
    *(
        case("LiftedSBDO", lifted_sbdo, SQUARE, mixed=True, pbc=pbc)
        for pbc in (False, True)
    ),
    *(
        case("LinesSBDO", lines_sbdo, SQUARE, mixed=True, pbc=pbc)
        for pbc in (False, True)
    ),
    case(
        "BackflowSBS",
        partial(backflow, encoder="graph", kraus_dim=K, overlap=0.6),
        SQUARE,
        mixed=True,
        kraus_dim=K,
        initial_overlap=0.6,
    ),
    case("PEPDO", partial(pepdo, exact=False), PEPS, mixed=True),
    case("PEPDOExact", partial(pepdo, exact=True), PEPS, mixed=True),
]


@pytest.mark.parametrize(
    ("model", "make", "n_sites", "mixed", "pbc", "sizes", "kwargs"), ENLARGE
)
def test_enlarge_reproduces_the_smaller_model(
    model, make, n_sites, mixed, pbc, sizes, kwargs, monkeypatch
):
    """log ψ(s), or log ρ(s, s'), of the small model survives the embedding.

    Without the padding noise the extra bonds (hidden units) are exactly zero
    (log cosh 0 = 0), so the values agree to rounding. The default noise of
    1e-3 moves them by at most a few 1e-4 here, but does move them.
    """
    hi = hilbert(n_sites)
    small, large = (make(hi, size, pbc) for size in sizes)
    old = random_params(small, n_sites, mixed)
    new = random_params(large, n_sites, mixed, seed=2)
    x = configurations(n_sites, mixed, seed=3)
    expected = jax.jit(small.apply)({"params": old}, x)
    apply = jax.jit(large.apply)
    options = dict(
        pbc=pbc,
        dtype=jnp.float64,
        bond_dim=sizes[1],
        bond_dim_old=sizes[0],
        **kwargs,
    )

    def ratio():
        return np.exp(
            apply({"params": enlarge(model, old, new, **options)}, x) - expected
        )

    np.random.seed(0)
    noisy = ratio()
    monkeypatch.setattr(surgery, "_PAD_STD", 0.0)
    np.testing.assert_allclose(ratio(), 1, atol=1e-12)
    np.testing.assert_allclose(noisy, 1, atol=1e-3)
    assert np.abs(noisy - 1).max() > 1e-8


def test_diagonal_strings_are_added_as_factors_of_one(monkeypatch):
    """A new string is noise around ones, so it moves log ψ by its sum over sites.

    Noise on a new diagonal bond would only enter as a product over all sites.
    """
    hi = hilbert(SQUARE)
    small, large = (
        M.DiagSBS(hi, num_strings=n, bond_dim=2, log_mode=True) for n in (2, 5)
    )
    old = random_params(small, SQUARE, False)
    new = random_params(large, SQUARE, False, seed=2)
    x = configurations(SQUARE, False, seed=3)
    expected = small.apply({"params": old}, x)

    def ratio():
        grown = enlarge("DiagSBS", old, new, pbc=False, dtype=jnp.float64)
        return np.exp(large.apply({"params": grown}, x) - expected)

    np.random.seed(0)
    noisy = ratio()
    monkeypatch.setattr(surgery, "_PAD_STD", 0.0)
    np.testing.assert_allclose(ratio(), 1, atol=1e-12)
    np.testing.assert_allclose(noisy, 1, atol=3e-2)
    assert np.abs(noisy - 1).max() > 1e-8


def maximally_mixed_violation(model, params, n_sites):
    """Spread of log ρ(s, s) and the largest |ρ(s, s')| / sqrt(ρ(s, s) ρ(s', s')).

    Both vanish for a state proportional to the identity.
    """
    hi = hilbert(n_sites)
    s, t = (hi.random_state(jax.random.key(seed), BATCH) for seed in (4, 5))
    distinct = np.any(s != t, axis=-1)
    log_ρ = jax.jit(model.apply)
    diag_s, diag_t = (log_ρ({"params": params}, jnp.hstack((a, a))) for a in (s, t))
    off = log_ρ({"params": params}, jnp.hstack((s, t)))
    spread = np.ptp(diag_s.real)
    coherence = np.exp(off.real - (diag_s.real + diag_t.real) / 2)[distinct].max()
    np.testing.assert_allclose(diag_s.imag, 0, atol=1e-12)
    return spread, coherence


IDENTITY = [
    case("NDM", ndm, CHAIN, mixed=True),
    *(case("MPDO", mpdo, CHAIN, mixed=True, pbc=pbc) for pbc in (False, True)),
    *(
        case("SnakeSBDO", snake_sbdo, SQUARE, mixed=True, pbc=pbc)
        for pbc in (False, True)
    ),
    *(
        case("LiftedSBDO", lifted_sbdo, SQUARE, mixed=True, pbc=pbc)
        for pbc in (False, True)
    ),
    case("PEPDO", partial(pepdo, exact=False, c=2), PEPS, mixed=True),
    case("PEPDOExact", partial(pepdo, exact=True), PEPS, mixed=True),
]


@pytest.mark.parametrize(
    ("model", "make", "n_sites", "mixed", "pbc", "sizes", "kwargs"), IDENTITY
)
def test_identity_start_is_nearly_maximally_mixed(
    model, make, n_sites, mixed, pbc, sizes, kwargs
):
    """From a fresh initialisation, ρ̃ becomes nearly proportional to the identity.

    Tensor networks get I / sqrt(2) in the all-zero bond channel, NDM kills
    the coherences through cosh(i pi / 2) = 0. The remaining random entries
    (std 0.01) leave a spread of a few 1e-2 on the diagonal and coherences
    below 1e-3, while the fresh initialisation has coherences of order one.
    """
    ansatz = make(hilbert(n_sites), sizes[0], pbc)
    fresh = initial_params(ansatz, n_sites, mixed)
    params = identity_start(
        model,
        fresh,
        n_sites=n_sites,
        pbc=pbc,
        bond_dim=sizes[0],
        kraus_dim=K,
        dtype=jnp.float64,
    )
    spread, coherence = maximally_mixed_violation(ansatz, params, n_sites)
    assert spread < 0.1
    assert coherence < 1e-2
    assert max(maximally_mixed_violation(ansatz, fresh, n_sites)) > 0.5


def test_unsupported_models_raise():
    params = {"params": {}}
    with pytest.raises(ValueError, match="EPS"):
        enlarge("EPS", params, params, pbc=False, dtype=jnp.float64)
    with pytest.raises(ValueError, match="MPS"):
        identity_start(
            "MPS", params, n_sites=4, pbc=False, bond_dim=2, kraus_dim=K, dtype=float
        )
    with pytest.raises(ValueError, match="kraus_dim"):
        identity_start(
            "MPDO", params, n_sites=4, pbc=False, bond_dim=2, kraus_dim=3, dtype=float
        )
