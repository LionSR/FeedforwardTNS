"""Ansatz models against independent NumPy contractions on small lattices."""

from functools import partial
from operator import itemgetter

import jax
import jax.numpy as jnp
import netket as nk
import numpy as np
import pytest
from flax import linen as nn

import netketx as nkx
from netketx.models import _chain, _plaquette
from netketx.models.utils import snake_orderings

jax.config.update("jax_enable_x64", True)

D, K = 3, 2
DTYPES = [jnp.float64, jnp.complex128]


def setup(model, sites, mixed=False, batch=5, seed=0):
    """Perturbed parameters, a batch of states and their local indices."""
    hi = model.hilbert
    x = hi.random_state(jax.random.key(seed), (batch, 2 if mixed else 1))
    x = x.reshape(batch, -1)
    params = model.init(jax.random.key(seed + 1), x)
    noise = np.random.default_rng(seed)
    params = jax.tree.map(
        lambda p: p + 0.3 * noise.normal(size=p.shape).astype(p.dtype), params
    )
    labels = np.asarray(hi.states_to_local_indices(x)).reshape(batch, -1, sites)
    return params, x, labels


def identity_tail(shape, n):
    """The reference point of the stored tensors: C-ordered copies of eye(n)."""
    return np.resize(np.eye(n), shape)


def open_chain(left, middle, right, s):
    v = left[s[0]]
    for a, q in zip(middle, s[1:-1]):
        v = v @ a[q]
    return v @ right[s[-1]]


def closed_chain(tensors, s):
    m = np.eye(tensors.shape[-1])
    for a, q in zip(tensors, s):
        m = m @ a[q]
    return np.trace(m)


def transfer(a, q, p):
    """Double-layer matrix of one site, rows (i, l) and columns (j, m)."""
    n = a.shape[1]
    return np.einsum("ijk,lmk->iljm", a[q], a[p].conj()).reshape(n * n, n * n)


def open_chain_mixed(left, middle, right, s, t):
    v = np.einsum("ik,lk->il", left[s[0]], left[t[0]].conj()).reshape(-1)
    for a, q, p in zip(middle, s[1:-1], t[1:-1]):
        v = v @ transfer(a, q, p)
    return v @ np.einsum("ik,lk->il", right[s[-1]], right[t[-1]].conj()).reshape(-1)


def closed_chain_mixed(tensors, s, t):
    m = np.eye(tensors.shape[2] ** 2)
    for a, q, p in zip(tensors, s, t):
        m = m @ transfer(a, q, p)
    return np.trace(m)


def diagonal(tensors, s):
    return np.prod([a[q] for a, q in zip(tensors, s)], axis=0).sum()


def diagonal_mixed(tensors, s, t):
    site = [a[q] @ a[p].conj().T for a, q, p in zip(tensors, s, t)]
    return np.prod(site, axis=0).sum()


def mps_tensors(p):
    """Tensors of an MPS or MPDO from its stored parameters."""
    p = {k: np.asarray(v) for k, v in p.items()}
    bulk = p["middle_tensors" if "left_tensors" in p else "tensors"]
    # [sites, d, D, D] for a pure state, with a trailing Kraus axis otherwise.
    tail = bulk.shape[2:]
    bulk = bulk + identity_tail(tail, tail[0])
    if "left_tensors" in p:
        return p["left_tensors"] + 1, bulk, p["right_tensors"] + 1
    return (bulk,)


def check(model, params, x, expected):
    """Raw and log mode both reproduce ``expected``; log mode is complex."""
    raw = model.clone(log_mode=False).apply(params, x)
    np.testing.assert_allclose(raw, expected, rtol=1e-10)
    log = model.clone(log_mode=True).apply(params, x)
    assert jnp.iscomplexobj(log)
    np.testing.assert_allclose(np.exp(log), expected, rtol=1e-10)


@pytest.mark.parametrize("dtype", DTYPES)
def test_mps(dtype):
    hi = nk.hilbert.Spin(0.5, 6)

    model = nkx.models.MPSOpen(hi, bond_dim=D, param_dtype=dtype)
    params, x, labels = setup(model, 6)
    tensors = mps_tensors(params["params"])
    check(model, params, x, [open_chain(*tensors, s) for s in labels[:, 0]])

    model = nkx.models.MPSPeriodic(hi, bond_dim=D, symperiod=2, param_dtype=dtype)
    params, x, labels = setup(model, 6)
    tensors = np.tile(*mps_tensors(params["params"]), (3, 1, 1, 1))
    check(model, params, x, [closed_chain(tensors, s) for s in labels[:, 0]])

    model = nkx.models.DiagMPS(hi, bond_dim=D, param_dtype=dtype)
    params, x, labels = setup(model, 6)
    tensors = np.asarray(params["params"]["tensors"]) + 1
    check(model, params, x, [diagonal(tensors, s) for s in labels[:, 0]])


@pytest.mark.parametrize("dtype", DTYPES)
def test_mpdo(dtype):
    hi = nk.hilbert.Spin(0.5, 5)
    kw = dict(bond_dim=D, kraus_dim=K, param_dtype=dtype)

    model = nkx.models.MPDOOpen(hi, **kw)
    params, x, labels = setup(model, 5, mixed=True)
    tensors = mps_tensors(params["params"])
    check(model, params, x, [open_chain_mixed(*tensors, s, t) for s, t in labels])

    model = nkx.models.MPDOPeriodic(hi, **kw)
    params, x, labels = setup(model, 5, mixed=True)
    (tensors,) = mps_tensors(params["params"])
    check(model, params, x, [closed_chain_mixed(tensors, s, t) for s, t in labels])

    model = nkx.models.DiagMPDO(hi, **kw)
    params, x, labels = setup(model, 5, mixed=True)
    tensors = np.asarray(params["params"]["tensors"]) + 1
    check(model, params, x, [diagonal_mixed(tensors, s, t) for s, t in labels])


def strings(name, kind, unit, L):
    """(parameter collection, index within it, sites visited) for each string."""
    rows = np.arange(L * L).reshape(L, L)
    if name == "Snake":
        orderings = snake_orderings(L * L)
        return [(f"{unit}_list_{k}", None, path) for k, path in enumerate(orderings)]
    if name == "Lines2D":
        # The "horizontal" strings historically run along the columns.
        return [
            (f"{way}_{unit}_list_{k}", None, path)
            for way, paths in (("horizontal", rows.T), ("vertical", rows))
            for k, path in enumerate(paths)
        ]
    return [
        (f"{kind.lower()}_{way}", k, path)
        for way, paths in (("horizontal", rows), ("vertical", rows.T))
        for k, path in enumerate(paths)
    ]


@pytest.mark.parametrize("pbc", [False, True])
@pytest.mark.parametrize("name", ["Snake", "Lines2D", "Lifted2D"])
@pytest.mark.parametrize("mixed", [False, True])
def test_string_bond(name, pbc, mixed):
    L = 3
    hi = nk.hilbert.Spin(0.5, L * L)
    kind, unit = ("SBDO", "mpdo") if mixed else ("SBS", "mps")
    # np.all(graph.pbc) is a boolean of NumPy.
    kw = dict(bond_dim=2, pbc=np.bool_(pbc), param_dtype=jnp.complex128)
    if mixed:
        kw["kraus_dim"] = K
    if name == "Snake":
        kw["num_strings"] = 4
    model = getattr(nkx.models, name + kind)(hi, **kw)
    params, x, labels = setup(model, L * L, mixed=mixed)

    reference = {
        (False, False): open_chain,
        (False, True): closed_chain,
        (True, False): open_chain_mixed,
        (True, True): closed_chain_mixed,
    }[mixed, pbc]
    expected = np.ones(len(x), complex)
    for collection, index, path in strings(name, kind, unit, L):
        stored = params["params"][collection]
        if index is not None:
            stored = jax.tree.map(itemgetter(index), stored)
        tensors = mps_tensors(stored)
        expected *= [reference(*tensors, *(s[path] for s in b)) for b in labels]
    check(model, params, x, expected)


def test_shapes_that_do_not_fit():
    """A cell that does not tile the chain, and rows of a lattice that is no square."""
    chain = nkx.models.MPSPeriodic(nk.hilbert.Spin(0.5, 6), bond_dim=2, symperiod=4)
    lattice = nkx.models.Lifted2DSBS(nk.hilbert.Spin(0.5, 8), bond_dim=2)
    with pytest.raises(ValueError, match="does not divide"):
        setup(chain, 6)
    with pytest.raises(ValueError, match="do not form"):
        setup(lattice, 8)


@pytest.mark.parametrize("mixed", [False, True])
def test_diagonal_string_bond(mixed):
    hi = nk.hilbert.Spin(0.5, 6)
    if mixed:
        model = nkx.models.DiagSBDO(hi, num_strings=3, bond_dim=D, kraus_dim=K)
    else:
        model = nkx.models.DiagSBS(hi, num_strings=3, bond_dim=D)
    params, x, labels = setup(model, 6, mixed=mixed)
    stored = np.asarray(params["params"]["tensors"])
    tensors = stored + (1 / D**2 if mixed else 1)
    reference = diagonal_mixed if mixed else diagonal
    expected = [np.prod([reference(a, *b) for a in tensors]) for b in labels]
    check(model, params, x, expected)


CHAINS = [
    (_chain.open_chain, [(2, D), (4, 2, D, D), (2, D)], 1),
    (_chain.closed_chain, [(6, 2, D, D)], 1),
    (_chain.open_chain_mixed, [(2, D, K), (4, 2, D, D, K), (2, D, K)], 2),
    (_chain.closed_chain_mixed, [(6, 2, D, D, K)], 2),
    (_chain.diagonal_chain, [(6, 2, D)], 1),
    (_chain.diagonal_chain_mixed, [(6, 2, D, K)], 2),
]


@pytest.mark.parametrize(("kernel", "shapes", "arity"), CHAINS)
def test_strings_batched_or_looped(kernel, shapes, arity):
    """Both ways of combining strings agree, as do stacked and listed tensors."""
    rng = np.random.default_rng(0)
    strings = 3
    stacked = [jnp.asarray(rng.normal(size=(strings, *s))) for s in shapes]
    stacked = tuple(stacked) if len(stacked) > 1 else stacked[0]
    listed = _chain.unstack(stacked)
    labels = [jnp.asarray(rng.integers(0, 2, (4, strings, 6))) for _ in range(arity)]
    for log in (False, True):
        run = partial(_chain.contract_strings, kernel, log=log)
        values = [
            run(tensors, *labels, batched=batched)
            for tensors in (stacked, listed)
            for batched in (False, True)
        ]
        for value in values[1:]:
            np.testing.assert_allclose(value, values[0], rtol=1e-10)


@pytest.mark.parametrize(("kernel", "shapes", "arity"), CHAINS)
def test_chains_multiply_in_full_precision(kernel, shapes, arity):
    """A GPU rounds float32 products to three digits by default, also those of the derivative."""
    if kernel is _chain.open_chain_mixed:
        # The form for a GPU.
        kernel = partial(kernel, shared=True)
    tensors = tuple(jnp.ones(s, jnp.float32) for s in shapes)
    tensors = tensors if len(tensors) > 1 else tensors[0]
    labels = [jnp.zeros((4, 6), int)] * arity

    @jax.jit
    def total(tensors):
        return _chain.contract(kernel, tensors, *labels, log=True).real.sum()

    program = str(jax.make_jaxpr(jax.jit(jax.grad(total)))(tensors))
    full = "precision=(Precision.HIGHEST, Precision.HIGHEST)"
    products = program.count("dot_general[")
    assert products == program.count(full)
    assert products > 0


def test_log_mode_survives_overflow():
    """(1 + 2 D)^N overflows a float; its logarithm does not."""
    N = 400
    hi = nk.hilbert.Spin(0.5, N)
    model = nkx.models.MPSPeriodic(hi, bond_dim=D, symperiod=1, log_mode=True)
    x = hi.random_state(jax.random.key(0), 3)
    params = jax.tree.map(lambda p: p * 0 + 2, model.init(jax.random.key(1), x))
    # Every matrix is 1 + 2 J with J all ones: eigenvalues 1 + 2 D and 1.
    np.testing.assert_allclose(
        model.apply(params, x).real, N * np.log(1 + 2 * D), rtol=1e-12
    )
    assert not np.isfinite(model.clone(log_mode=False).apply(params, x)).any()


@pytest.mark.parametrize("log_mode", [False, True])
def test_gradient_through_checkpointed_sweep(log_mode):
    hi = nk.hilbert.Spin(0.5, 20)
    model = nkx.models.MPSOpen(hi, bond_dim=D, log_mode=log_mode)
    params, x, _ = setup(model, 20)

    def loss(p):
        return model.apply(p, x).real.sum()

    direction = jax.tree.map(
        lambda p: np.random.default_rng(1).normal(size=p.shape), params
    )
    grad = jax.grad(loss)(params)
    slope = sum(map(jnp.vdot, jax.tree.leaves(grad), jax.tree.leaves(direction)))
    h = 1e-6

    def shifted(step):
        return loss(jax.tree.map(lambda p, v: p + step * v, params, direction))

    np.testing.assert_allclose(slope, (shifted(h) - shifted(-h)) / (2 * h), rtol=1e-6)


class Plaquettes:
    """The convolution hyperparameters that fix a set of plaquettes."""

    def __init__(self, filter_shape, strides=1, padding="VALID", lhs=None, rhs=None):
        self.filter_shape = filter_shape
        self.window_strides = strides
        self.padding = padding
        self.lhs_dilation = lhs
        self.rhs_dilation = rhs


@pytest.mark.parametrize(
    ("shape", "plaquettes"),
    [
        ((7,), Plaquettes((3,))),
        ((7,), Plaquettes((3,), strides=2, padding="SAME")),
        ((7,), Plaquettes((2,), padding="CIRCULAR", rhs=2)),
        ((4, 4), Plaquettes((2, 2))),
        ((4, 4), Plaquettes((2, 3), padding="CIRCULAR")),
        ((4, 4), Plaquettes((2, 2), strides=(1, 2), padding=[(1, 0), (0, 2)])),
        ((4, 4), Plaquettes((2, 2), padding=1, lhs=(2, 1), rhs=(1, 2))),
        ((5, 5), Plaquettes((3, 3), strides=2, padding="SAME")),
    ],
)
def test_plaquette_sites_follow_convolution(shape, plaquettes):
    """The static site table is what ``lax.conv_general_dilated_patches`` reads."""
    p = plaquettes
    sites = _plaquette.plaquette_sites(p, shape)
    image = np.arange(1.0, np.prod(shape) + 1).reshape(1, *shape, 1)
    padding = p.padding
    if padding == "CIRCULAR":
        rhs = _plaquette.maybe_broadcast(p.rhs_dilation, p.filter_shape)
        span = [(k - 1) * r + 1 for k, r in zip(p.filter_shape, rhs)]
        pads = [(0, 0), *(((k - 1) // 2, k // 2) for k in span), (0, 0)]
        image, padding = np.pad(image, pads, mode="wrap"), "VALID"
    elif isinstance(padding, int):
        padding = [(padding, padding)] * len(shape)
    broadcast = partial(_plaquette.maybe_broadcast, filter_shape=p.filter_shape)
    # On a CUDA GPU a convolution needs cuDNN, which dropped Volta and older cards.
    # NetKet sets a mesh of all GPUs, and a mesh overrides the default device.
    with jax.set_mesh(jax.sharding.Mesh(jax.local_devices(backend="cpu"), "i")):
        patches = jax.lax.conv_general_dilated_patches(
            image,
            p.filter_shape,
            broadcast(p.window_strides),
            padding,
            broadcast(p.lhs_dilation),
            broadcast(p.rhs_dilation),
            ("NHWC", "HWIO", "NHWC") if len(shape) == 2 else ("NWC", "WIO", "NWC"),
        )
    expected = np.asarray(patches)[0].astype(int) - 1
    np.testing.assert_array_equal(sites.reshape(expected.shape), expected)


def test_plaquettes_larger_than_the_lattice():
    with pytest.raises(ValueError, match="do not fit"):
        _plaquette.plaquette_sites(Plaquettes((2, 3)), (4, 2))


@pytest.mark.parametrize("shared", [False, True])
@pytest.mark.parametrize("mixed", [False, True])
@pytest.mark.parametrize("k", [2, 3])
def test_entangled_plaquettes(k, shared, mixed):
    hi = nk.hilbert.Spin(0.5, 9)
    name = ("EPDO" if mixed else "EPS") + ("_shared" if shared else "")
    kw = {"kraus_dim": K} if mixed else {}
    model = getattr(nkx.models, name)(hi, filter_shape=(k, k), padding="CIRCULAR", **kw)
    params, x, labels = setup(model, 9, mixed=mixed)
    stored = params["params"]["EPDO_tensors" if mixed else "EPS"]
    tensors = np.asarray(stored) + 1
    if shared:
        tensors = np.broadcast_to(tensors, (3, 3, *tensors.shape))

    def number(s, r, c):
        """Read the plaquette at (r, c) as a binary number, first entry first."""
        lo = (k - 1) // 2  # circular padding puts this many sites before (r, c)
        window = np.arange(k) - lo
        cells = ((r + window) % 3)[:, None] * 3 + (c + window) % 3
        if mixed:  # the EPDO counts the plaquette entries column-major
            cells = cells.T
        return int("".join(str(s[cell]) for cell in cells.reshape(-1)), 2)

    def factor(b, r, c):
        if not mixed:
            return tensors[r, c, number(b[0], r, c)]
        s, t = b
        return tensors[r, c, number(s, r, c)] @ tensors[r, c, number(t, r, c)].conj()

    expected = [
        np.prod([factor(b, r, c) for r in range(3) for c in range(3)]) for b in labels
    ]
    check(model, params, x, expected)


class DeepEPS(nn.Module):
    """Three plaquette layers over a chain: 8 sites -> 6 -> 4 -> 2 plaquettes."""

    hilbert: nk.hilbert.Spin
    log_mode: bool = False

    @nn.compact
    def __call__(self, x):
        m = nkx.models
        h = m.EPSFirstLayer(self.hilbert, bond_dim_out=2, filter_shape=(3,))(x)
        h = m.EPSMiddleLayer(bond_dim_out=2, filter_shape=(3,))(h)
        return m.EPSFinalLayer(filter_shape=(3,), log_mode=self.log_mode)(h)


def test_deep_entangled_plaquettes():
    model = DeepEPS(nk.hilbert.Spin(0.5, 8))
    params, x, labels = setup(model, 8)
    first, middle, final = (
        np.asarray(params["params"][f"EPS{layer}Layer_0"][f"EPS_{layer.lower()}"]) + 1
        for layer in ("First", "Middle", "Final")
    )

    def window(features, p):
        """Kronecker product of the three feature vectors of plaquette p.

        The entries are stored feature-major and read back entry-major.
        """
        rows = features[p : p + 3].T.reshape(3, -1)
        return np.kron(rows[0], np.kron(rows[1], rows[2]))

    def amplitude(s):
        h = [first[p, int("".join(map(str, s[p : p + 3])), 2)] for p in range(6)]
        h = [middle[p] @ window(np.array(h), p) for p in range(4)]
        return np.prod([final[p] @ window(np.array(h), p) for p in range(2)])

    check(model, params, x, [amplitude(s[0]) for s in labels])


def dense_peps(sites, s):
    """Contract an L x L network bond by bond with one einsum.

    Legs after the physical index: the vertical leg towards the nearer
    horizontal boundary (middle rows only), left, right, and the vertical leg
    towards the middle of the lattice. The middle row of an odd L is oriented
    like the rows above it.
    """
    L = len(s)

    def h(r, c):  # bond between (r, c) and (r, c + 1)
        return L * r + c

    def v(r, c):  # bond between (r, c) and (r + 1, c)
        return L * L + L * r + c

    rows = [
        (sites.left_up, sites.up, sites.right_up),
        *zip(sites.left, sites.grid, sites.right),
        (sites.left_dn, sites.dn, sites.right_dn),
    ]
    operands = []
    for r, (left, middle, right) in enumerate(rows):
        outer, inner = (r - 1, r) if r < (L + 1) // 2 else (r, r - 1)
        for c, tensor in enumerate((left, *middle, right)):
            legs = [] if r in (0, L - 1) else [v(outer, c)]
            legs += [h(r, c - 1)] if c > 0 else []
            legs += [h(r, c)] if c < L - 1 else []
            legs += [v(inner, c)]
            operands += [np.asarray(tensor)[s[r, c]], legs]
    # Without a limit of its own, NumPy keeps no intermediate larger than a tensor
    # and sums over all the remaining bonds at once.
    return np.einsum(*operands, [], optimize=("greedy", 10**6))


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("L", [3, 4, 5])
def test_peps(L, dtype):
    hi = nk.hilbert.Spin(0.5, L * L)
    exact = nkx.models.PEPSOpenExact(hi, bond_dim=2, param_dtype=dtype)
    params, x, labels = setup(exact, L * L, batch=3)
    sites = exact.bind(params).sites()
    expected = [dense_peps(sites, s.reshape(L, L)) for s in labels[:, 0]]
    check(exact, params, x, expected)
    # A boundary holds at most (L + 1) // 2 rows: bonds of c * bond_dim are not
    # truncated, so the function and its gradient are the exact ones, also
    # through the logarithm.
    c = 2 ** ((L + 1) // 2 - 1)
    for svd_type in ("eigh", "builtin"):
        model = nkx.models.PEPSOpen(
            hi, bond_dim=2, c=c, svd_type=svd_type, param_dtype=dtype
        )
        np.testing.assert_allclose(model.apply(params, x), expected, rtol=1e-8)
        for log_mode in (False, True):
            got, wanted = (
                jax.grad(total(m.clone(log_mode=log_mode), x))(params)
                for m in (model, exact)
            )
            scale = max(np.abs(leaf).max() for leaf in jax.tree.leaves(wanted))
            close = partial(np.testing.assert_allclose, atol=1e-8 * scale)
            jax.tree.map(close, got, wanted)


def total(model, x):
    """A real number that depends on every amplitude."""

    def loss(params):
        out = model.apply(params, x)
        return jnp.sum(out.real) + jnp.sum(out.imag)

    return loss


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("svd_type", ["eigh", "builtin"])
@pytest.mark.parametrize("c", [1, 2, 3])
def test_truncated_peps_gradient(c, svd_type, dtype):
    """Truncating, exactly filled and padded boundary bonds on a 6 x 6 lattice.

    With c = 3 the bond after the first row (4) is below the limit (6) and is
    padded; the second row is then truncated from 12 to 6.
    """
    hi = nk.hilbert.Spin(0.5, 36)
    model = nkx.models.PEPSOpen(
        hi, bond_dim=2, c=c, svd_type=svd_type, param_dtype=dtype
    )
    params, x, _ = setup(model, 36, batch=2)
    loss = total(model, x)
    rng = np.random.default_rng(3)

    def random_like(p):
        step = rng.normal(size=p.shape)
        if jnp.iscomplexobj(p):
            step = step + 1j * rng.normal(size=p.shape)
        return jnp.asarray(step, p.dtype)

    direction = jax.tree.map(random_like, params)

    def moved(h):
        return jax.tree.map(lambda p, d: p + h * d, params, direction)

    # The amplitude must not depend on how the decomposition fills a null space.
    np.testing.assert_allclose(loss(moved(1e-9)), loss(params), rtol=1e-6)
    slope = (loss(moved(1e-6)) - loss(moved(-1e-6))) / 2e-6
    gradient = jax.grad(loss)(params)
    # jax.grad returns the conjugate of the gradient of a real function.
    along = sum(
        jnp.sum(g * d).real
        for g, d in zip(jax.tree.leaves(gradient), jax.tree.leaves(direction))
    )
    np.testing.assert_allclose(along, slope, rtol=1e-5)


@pytest.mark.parametrize("svd_type", ["eigh", "builtin"])
def test_gradient_with_random_phases(svd_type, monkeypatch):
    """The phases of singular vectors are free and must not enter the gradient.

    A GPU that repeats a decomposition in the backward pass can return other
    ones than in the forward pass. Here every decomposition draws new ones.
    """
    hi = nk.hilbert.Spin(0.5, 36)
    model = nkx.models.PEPSOpen(
        hi, bond_dim=2, c=2, svd_type=svd_type, param_dtype=complex
    )
    params, x, _ = setup(model, 36, batch=2)
    expected = jax.grad(total(model, x))(params)

    eigh, svd = jnp.linalg.eigh, jnp.linalg.svd
    rng = np.random.default_rng(4)

    def draw(s):
        return np.exp(2j * np.pi * rng.random(s.shape))

    def phases(s):
        like = jax.ShapeDtypeStruct(s.shape, complex)
        return jax.pure_callback(draw, like, s, vmap_method="expand_dims")

    def turned_eigh(a):
        w, v = eigh(a)
        return w, v * phases(w)

    def turned_svd(a, **kw):
        u, s, vh = svd(a, **kw)
        z = phases(s)
        return u * z, s, z.conj()[:, None] * vh

    monkeypatch.setattr(jnp.linalg, "eigh", turned_eigh)
    monkeypatch.setattr(jnp.linalg, "svd", turned_svd)
    got = jax.jit(jax.grad(total(model, x)))(params)
    scale = max(np.abs(leaf).max() for leaf in jax.tree.leaves(expected))
    close = partial(np.testing.assert_allclose, atol=1e-8 * scale)
    jax.tree.map(close, got, expected)


def test_truncated_peps_multiplies_in_full_precision():
    """An A100 or newer GPU rounds float32 products to four digits by default."""
    hi = nk.hilbert.Spin(0.5, 36)
    model = nkx.models.PEPSOpen(hi, bond_dim=2, param_dtype=jnp.float32)
    params, x, _ = setup(model, 36, batch=2)
    gradient = jax.jit(jax.grad(jax.jit(total(model, x))))
    program = str(jax.make_jaxpr(gradient)(params))
    full = "precision=(Precision.HIGHEST, Precision.HIGHEST)"
    assert program.count("dot_general[") == program.count(full) > 0


@pytest.mark.parametrize("L", [3, 4])
def test_pepdo(L):
    hi = nk.hilbert.Spin(0.5, L * L)
    exact = nkx.models.PEPDOOpenExact(hi, bond_dim=2, kraus_dim=K)
    params, x, labels = setup(exact, L * L, mixed=True, batch=2)

    def double(tensor):
        """All d^2 double-layer tensors of one site: [d, d, D^2, ...]."""
        legs = tensor.ndim - 2
        out = np.tensordot(tensor, tensor.conj(), axes=(-1, -1))
        order = [0, legs + 1]
        order += [
            1 + leg + layer * (legs + 1) for leg in range(legs) for layer in (0, 1)
        ]
        out = out.transpose(order)
        return out.reshape(2, 2, *(n * n for n in tensor.shape[1:-1]))

    def double_all(a, n):
        """Apply ``double`` to site tensors of rank n on the leading axes."""
        lead = a.shape[: a.ndim - n]
        flat = np.asarray(a).reshape(-1, *a.shape[len(lead) :])
        out = np.stack([double(tensor) for tensor in flat])
        return out.reshape(*lead, 4, *(4,) * (n - 2))

    sites = exact.bind(params).sites()
    sites = type(sites)(*map(double_all, sites, [4, 4, 4, 4, 5, 5, 5, 5, 6]))
    pairs = labels[:, 0] * 2 + labels[:, 1]
    expected = [dense_peps(sites, pair.reshape(L, L)) for pair in pairs]
    check(exact, params, x, expected)
    # c * bond_dim**2 = 16: the boundary bonds of at most two rows are not truncated.
    wanted = jax.grad(total(exact, x))(params)
    scale = max(np.abs(leaf).max() for leaf in jax.tree.leaves(wanted))
    for svd_type in ("eigh", "builtin"):
        model = nkx.models.PEPDOOpen(
            hi, bond_dim=2, kraus_dim=K, c=4, svd_type=svd_type
        )
        np.testing.assert_allclose(model.apply(params, x), expected, rtol=1e-8)
        jax.tree.map(
            lambda a, b: np.testing.assert_allclose(a, b, atol=1e-7 * scale),
            jax.grad(total(model, x))(params),
            wanted,
        )


@pytest.mark.parametrize("name", ["RBM", "NDM", "Jastrow"])
def test_neural_models_are_those_of_netket(name):
    hi = nk.hilbert.Spin(0.5, 4)
    x = hi.random_state(jax.random.key(0), (5, 2 if name == "NDM" else 1))
    x = x.reshape(5, -1)
    model = getattr(nkx.models, name)()
    params = model.init(jax.random.key(1), x)
    log = getattr(nk.models, name)().apply(params, x)
    np.testing.assert_allclose(model.clone(log_mode=True).apply(params, x), log)
    np.testing.assert_allclose(model.apply(params, x), np.exp(log))


@pytest.mark.parametrize("log", [False, True])
@pytest.mark.parametrize("dtype", [jnp.float64, jnp.complex128])
def test_shared_products_of_a_density_matrix(dtype, log):
    """Both forms of a step of ``open_chain_mixed`` agree, also in their derivatives."""
    n, d, D, K, samples = 7, 3, 4, 2, 5
    keys = iter(jax.random.split(jax.random.key(3), 5))
    tensors = tuple(
        jax.random.normal(next(keys), shape, dtype)
        for shape in ((d, D, K), (n - 2, d, D, D, K), (d, D, K))
    )
    s, t = (jax.random.randint(next(keys), (samples, n), 0, d) for _ in range(2))
    cotangent = jnp.arange(1.0, samples + 1).astype(jnp.complex128 if log else dtype)

    def evaluate(shared):
        kernel = partial(_chain.open_chain_mixed, shared=shared)
        values, pullback = jax.vjp(
            lambda x: _chain.contract(kernel, x, s, t, log=log), tensors
        )
        return values, pullback(cotangent)

    check_equal = partial(np.testing.assert_allclose, rtol=1e-10)
    jax.tree.map(check_equal, evaluate(True), evaluate(False))
