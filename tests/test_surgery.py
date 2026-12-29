"""identity_start and enlarge for every ansatz that has them, on small lattices."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from netketx import experiment as x

jax.config.update("jax_enable_x64", True)

BATCH = 16
CHAIN, RING = (x.Ising(L=4, pbc=pbc) for pbc in (False, True))
SQUARE, TORUS = (x.Ising(L=3, dim=2, pbc=pbc) for pbc in (False, True))
PEPS = x.Ising(L=4, dim=2)


def configurations(ansatz, problem, seed):
    """Random s, or random (s, s') concatenated to 2N entries."""
    shape = BATCH, 1 + ansatz.mixed
    s = problem.hilbert().random_state(jax.random.key(seed), shape)
    return s.reshape(BATCH, -1)


def log_values(ansatz, problem, s):
    """The function of the parameters that returns log ψ(s), or log ρ(s, s')."""
    apply = jax.jit(ansatz.module(problem, problem.hilbert()).apply)
    return lambda params: apply({"params": params}, s)


def fresh(ansatz, problem, seed):
    init = jax.jit(ansatz.module(problem, problem.hilbert()).init)
    return init(jax.random.key(seed), configurations(ansatz, problem, 0))["params"]


def trained(ansatz, problem):
    """Parameters far from the reference point of the tensors."""
    noise = np.random.default_rng(1)

    def move(p):
        step = noise.normal(size=p.shape) * (1 + 1j * jnp.iscomplexobj(p))
        return p + jnp.asarray(0.3 * step, p.dtype)

    return jax.tree.map(move, fresh(ansatz, problem, 1))


def form(array):
    return array.shape, array.dtype


def case(problem, family, **options):
    """A family with its smaller and its larger size."""
    sizes = [{"alpha": 1}, {"alpha": 2}]
    if "bond_dim" in family.__struct_fields__:
        sizes = [{"bond_dim": 2}, {"bond_dim": 3}]
    if family is x.NDM:
        sizes = [s | {"ancilla": s["alpha"]} for s in sizes]
    label = "-".join([family.__name__, "pbc" if problem.pbc else "obc", *options])
    return pytest.param(problem, *(family(**s, **options) for s in sizes), id=label)


CASES = [
    case(CHAIN, x.RBM),
    case(CHAIN, x.RBM, visible_bias=False, hidden_bias=False),
    *(case(problem, x.MPS) for problem in (CHAIN, RING)),
    case(CHAIN, x.MPS, dtype="complex128"),
    *(
        case(problem, family)
        for family in (x.SnakeSBS, x.LinesSBS, x.LiftedSBS)
        for problem in (SQUARE, TORUS)
    ),
    *(
        case(SQUARE, x.BackflowSBS, patterns=("lines", "snakes"), encoder=encoder)
        for encoder in ("none", "dense", "graph")
    ),
    # c = 2 caps the boundary at 2 D = D² for D = 2: the small model is not truncated,
    # so neither is the zero-padded large one (its rank is that of the small one).
    case(PEPS, x.PEPS, c=2),
    case(PEPS, x.PEPS, exact=True),
    case(CHAIN, x.NDM),
    case(CHAIN, x.NDM, visible_bias=False, hidden_bias=False, ancilla_bias=False),
    *(case(problem, x.MPDO) for problem in (CHAIN, RING)),
    *(
        case(problem, family)
        for family in (x.SnakeSBDO, x.LinesSBDO, x.LiftedSBDO)
        for problem in (SQUARE, TORUS)
    ),
    case(SQUARE, x.BackflowSBDO, encoder="graph", initial_overlap=0.6),
    # c = 4 keeps the boundary of the D = 2 model at D⁴ = 16 untruncated.
    case(PEPS, x.PEPDO, c=4),
    case(PEPS, x.PEPDO, exact=True),
]


@pytest.mark.parametrize(("problem", "small", "large"), CASES)
def test_enlarge_reproduces_the_smaller_model(problem, small, large):
    """log ψ(s), or log ρ(s, s'), of the small model survives the embedding.

    If the new entries vanish, so do the extra bonds (log cosh 0 = 0 for the hidden
    units), and the values agree to rounding. A tenth of the fresh values moves them
    by less than 1e-2, but does move them.
    """
    s = configurations(small, problem, 3)
    old, new = trained(small, problem), fresh(large, problem, 2)
    expected = log_values(small, problem, s)(old)
    values = log_values(large, problem, s)

    def ratio(new):
        grown = large.grow(small, old, new, problem)
        assert jax.tree.map(form, grown) == jax.tree.map(form, new)
        return np.exp(values(grown) - expected)

    np.testing.assert_allclose(ratio(jax.tree.map(jnp.zeros_like, new)), 1, atol=1e-12)
    np.testing.assert_allclose(ratio(new), 1, atol=1e-2)
    assert np.abs(ratio(new) - 1).max() > 1e-8


def test_diagonal_strings_are_added_as_factors_of_one():
    """A new string is noise around ones, so it moves log ψ by its sum over sites.

    Noise on a new diagonal bond would only enter as a product over all sites.
    """
    small, large = (x.DiagSBS(strings=n, bond_dim=2) for n in (2, 5))
    s = configurations(small, SQUARE, 3)
    old, new = trained(small, SQUARE), fresh(large, SQUARE, 2)
    expected = log_values(small, SQUARE, s)(old)
    values = log_values(large, SQUARE, s)

    def ratio(new):
        return np.exp(values(large.grow(small, old, new, SQUARE)) - expected)

    np.testing.assert_allclose(ratio(jax.tree.map(jnp.zeros_like, new)), 1, atol=1e-12)
    np.testing.assert_allclose(ratio(new), 1, atol=3e-2)
    assert np.abs(ratio(new) - 1).max() > 1e-8


def test_only_the_bonds_of_a_backflow_state_grow():
    """New strings and a new encoder stay fresh; an encoder keeps its size."""
    small = x.BackflowSBS(patterns=("lines",), encoder="none")
    large = x.BackflowSBS(patterns=("lines", "snakes"), encoder="dense", features=2)
    old, new = trained(small, SQUARE), fresh(large, SQUARE, 2)
    grown = large.grow(small, old, new, SQUARE)
    assert grown.keys() == new.keys() > old.keys()
    jax.tree.map(np.testing.assert_allclose, grown, new | old)

    wider = x.BackflowSBS(patterns=("lines", "snakes"), encoder="dense", features=3)
    with pytest.raises(ValueError, match="encoder"):
        wider.grow(large, new, fresh(wider, SQUARE, 2), SQUARE)


@pytest.mark.parametrize(
    ("problem", "ansatz"),
    [
        (CHAIN, x.NDM(alpha=2, ancilla=2)),
        *((problem, x.MPDO(bond_dim=2)) for problem in (CHAIN, RING)),
        *(
            (problem, family(bond_dim=2))
            for family in (x.SnakeSBDO, x.LinesSBDO, x.LiftedSBDO)
            for problem in (SQUARE, TORUS)
        ),
        *((PEPS, x.PEPDO(bond_dim=2, exact=exact)) for exact in (False, True)),
    ],
    ids=str,
)
def test_identity_start_is_nearly_maximally_mixed(problem, ansatz):
    """From a fresh initialisation, ρ̃ becomes nearly proportional to the identity.

    Tensor networks get I / sqrt(2) in the entries whose bond indices are all zero,
    NDM kills the coherences through cosh(i pi / 2) = 0. The remaining random entries
    (std 0.01) leave a spread of a few 1e-2 on the diagonal and coherences below
    1e-3, while the fresh initialisation has coherences of order one.
    """
    hi = problem.hilbert()
    s, t = (hi.random_state(jax.random.key(seed), BATCH) for seed in (4, 5))
    distinct = np.any(s != t, axis=-1)
    pairs = jnp.vstack([jnp.hstack(pair) for pair in ((s, s), (t, t), (s, t))])
    log_rho = log_values(ansatz, problem, pairs)

    def violation(params):
        """Spread of log ρ(s, s), and the largest |ρ(s, s')| / sqrt(ρ(s, s) ρ(s', s')).

        Both vanish for a state proportional to the identity.
        """
        diag_s, diag_t, off = np.split(log_rho(params), 3)
        np.testing.assert_allclose(diag_s.imag, 0, atol=1e-12)
        coherence = np.exp(off.real - (diag_s.real + diag_t.real) / 2)[distinct]
        return np.ptp(diag_s.real), coherence.max()

    params = fresh(ansatz, problem, 1)
    spread, coherence = violation(ansatz.identity(params, problem))
    assert spread < 0.1
    assert coherence < 1e-2
    assert max(violation(params)) > 0.5


@pytest.mark.parametrize("ansatz", [x.EPS(width=2), x.DiagMPS()], ids=str)
def test_growth_of_other_models_raises(ansatz):
    params = fresh(ansatz, SQUARE, 1)
    with pytest.raises(ValueError, match=type(ansatz).__name__):
        ansatz.grow(ansatz, params, params, SQUARE)


@pytest.mark.parametrize(
    "ansatz",
    [x.RBM(), x.MPS(), x.MPDO(kraus_dim=3), x.EPDO(), x.BackflowSBDO()],
    ids=str,
)
def test_identity_start_of_other_models_raises(ansatz):
    with pytest.raises(ValueError, match="No identity start is known"):
        ansatz.identity({}, SQUARE)
