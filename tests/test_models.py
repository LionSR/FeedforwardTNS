"""Ansatz models against independent NumPy contractions on small lattices."""

from functools import partial

import jax
import jax.numpy as jnp
import netket as nk
import numpy as np
import pytest
from flax import linen as nn

import netketx as nkx
from netketx.models import _chain, _plaquette
from netketx.models.utils import get_orderings_2d_pure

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
        orderings = get_orderings_2d_pure(L * L)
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
    kw = dict(bond_dim=2, pbc=pbc, param_dtype=jnp.complex128)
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
            stored = jax.tree.map(lambda a: a[index], stored)
        tensors = mps_tensors(stored)
        expected *= [reference(*tensors, *(s[path] for s in b)) for b in labels]
    check(model, params, x, expected)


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


@pytest.mark.parametrize(
    "kernel, shapes, arity",
    [
        (_chain.open_chain, [(2, D), (4, 2, D, D), (2, D)], 1),
        (_chain.closed_chain, [(6, 2, D, D)], 1),
        (_chain.open_chain_mixed, [(2, D, K), (4, 2, D, D, K), (2, D, K)], 2),
        (_chain.closed_chain_mixed, [(6, 2, D, D, K)], 2),
        (_chain.diagonal_chain, [(6, 2, D)], 1),
        (_chain.diagonal_chain_mixed, [(6, 2, D, K)], 2),
    ],
)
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
    step = [
        loss(jax.tree.map(lambda p, v: p + sign * h * v, params, direction))
        for sign in (1, -1)
    ]
    np.testing.assert_allclose(slope, (step[0] - step[1]) / (2 * h), rtol=1e-6)


class Plaquettes:
    """The convolution hyperparameters that fix a set of plaquettes."""

    def __init__(self, filter_shape, strides=1, padding="VALID", lhs=None, rhs=None):
        self.filter_shape = filter_shape
        self.window_strides = strides
        self.padding = padding
        self.lhs_dilation = lhs
        self.rhs_dilation = rhs


@pytest.mark.parametrize(
    "shape, plaquettes",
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
    image = jnp.arange(1.0, np.prod(shape) + 1).reshape(1, *shape, 1)
    padding = p.padding
    if padding == "CIRCULAR":
        rhs = _plaquette.maybe_broadcast(p.rhs_dilation, p.filter_shape)
        span = [(k - 1) * r + 1 for k, r in zip(p.filter_shape, rhs)]
        pads = [(0, 0), *(((k - 1) // 2, k // 2) for k in span), (0, 0)]
        image, padding = jnp.pad(image, pads, mode="wrap"), "VALID"
    elif isinstance(padding, int):
        padding = [(padding, padding)] * len(shape)
    broadcast = partial(_plaquette.maybe_broadcast, filter_shape=p.filter_shape)
    patches = jax.lax.conv_general_dilated_patches(
        image,
        p.filter_shape,
        broadcast(p.window_strides),
        padding,
        broadcast(p.lhs_dilation),
        broadcast(p.rhs_dilation),
        ("NHWC", "HWIO", "NHWC") if len(shape) == 2 else ("NWC", "WIO", "NWC"),
    )
    expected = np.asarray(patches[0]).astype(int) - 1
    np.testing.assert_array_equal(sites.reshape(expected.shape), expected)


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
    shared: bool = False
    log_mode: bool = False

    @nn.compact
    def __call__(self, x):
        m = nkx.models
        first, middle, final = (
            (m.EPSSharedFirstLayer, m.EPSSharedMiddleLayer, m.EPSSharedFinalLayer)
            if self.shared
            else (m.EPSFirstLayer, m.EPSMiddleLayer, m.EPSFinalLayer)
        )
        h = first(hilbert=self.hilbert, bond_dim_out=2, filter_shape=(3,))(x)
        h = middle(bond_dim_out=2, filter_shape=(3,))(h)
        return final(filter_shape=(3,), log_mode=self.log_mode)(h)


@pytest.mark.parametrize("shared", [False, True])
def test_deep_entangled_plaquettes(shared):
    model = DeepEPS(nk.hilbert.Spin(0.5, 8), shared=shared)
    params, x, labels = setup(model, 8)
    prefix = "EPSShared" if shared else "EPS"
    first, middle, final = (
        np.asarray(params["params"][f"{prefix}{layer}Layer_0"][f"EPS_{layer.lower()}"])
        + 1
        for layer in ("First", "Middle", "Final")
    )
    if shared:
        first, middle, final = first[None], middle[None], final[None]

    def window(features, p):
        """Kronecker product of the three feature vectors of plaquette p.

        The entries are stored feature-major and read back entry-major.
        """
        rows = features[p : p + 3].T.reshape(3, -1)
        return np.kron(rows[0], np.kron(rows[1], rows[2]))

    def amplitude(s):
        h = [
            first[p % len(first), int("".join(map(str, s[p : p + 3])), 2)]
            for p in range(6)
        ]
        h = [middle[p % len(middle)] @ window(np.array(h), p) for p in range(4)]
        return np.prod(
            [final[p % len(final)] @ window(np.array(h), p) for p in range(2)]
        )

    check(model, params, x, [amplitude(s[0]) for s in labels])


def dense_peps(sites, s):
    """Contract a 4 x 4 network bond by bond with one einsum.

    Legs after the physical index: the vertical leg towards the nearer
    horizontal boundary (middle rows only), left, right, and the vertical leg
    towards the middle of the lattice.
    """

    def h(r, c):  # bond between (r, c) and (r, c + 1)
        return 4 * r + c

    def v(r, c):  # bond between (r, c) and (r + 1, c)
        return 16 + 4 * r + c

    rows = [
        (sites.left_up, sites.up, sites.right_up),
        (sites.left[0], sites.grid[0], sites.right[0]),
        (sites.left[1], sites.grid[1], sites.right[1]),
        (sites.left_dn, sites.dn, sites.right_dn),
    ]
    outer, inner = [None, 0, 2, None], [0, 1, 1, 2]
    operands = []
    for r, (left, middle, right) in enumerate(rows):
        for c, tensor in enumerate((left, *middle, right)):
            legs = [] if outer[r] is None else [v(outer[r], c)]
            legs += [h(r, c - 1)] if c > 0 else []
            legs += [h(r, c)] if c < 3 else []
            legs += [v(inner[r], c)]
            operands += [np.asarray(tensor)[s[r, c]], legs]
    return np.einsum(*operands, [], optimize="greedy")


@pytest.mark.parametrize("dtype", DTYPES)
def test_peps(dtype):
    hi = nk.hilbert.Spin(0.5, 16)
    exact = nkx.models.PEPSOpenExact(hi, bond_dim=2, param_dtype=dtype)
    params, x, labels = setup(exact, 16, batch=3)
    sites = exact.bind(params).sites()
    expected = [dense_peps(sites, s.reshape(4, 4)) for s in labels[:, 0]]
    check(exact, params, x, expected)
    # One row per boundary: bonds of 4 = c * bond_dim are not truncated, so the
    # function and its gradient are the exact ones, also through the logarithm.
    for svd_type in ("eigh", "builtin"):
        model = nkx.models.PEPSOpen(
            hi, bond_dim=2, c=2, svd_type=svd_type, param_dtype=dtype
        )
        np.testing.assert_allclose(model.apply(params, x), expected, rtol=1e-8)
        for log_mode in (False, True):
            got, wanted = (
                jax.grad(total(m.clone(log_mode=log_mode), x))(params)
                for m in (model, exact)
            )
            scale = max(np.abs(leaf).max() for leaf in jax.tree.leaves(wanted))
            jax.tree.map(
                lambda a, b: np.testing.assert_allclose(a, b, atol=1e-8 * scale),
                got,
                wanted,
            )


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


def test_pepdo():
    hi = nk.hilbert.Spin(0.5, 16)
    exact = nkx.models.PEPDOOpenExact(hi, bond_dim=2, kraus_dim=K)
    params, x, labels = setup(exact, 16, mixed=True, batch=2)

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
    expected = [dense_peps(sites, pair.reshape(4, 4)) for pair in pairs]
    check(exact, params, x, expected)
    # c * bond_dim**2 = 16: the boundary bonds are not truncated.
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


@pytest.mark.parametrize("alpha, beta", [(1, 1), (2, 3)])
def test_symmetric_ndm_is_ndm_with_tied_weights(alpha, beta):
    """``NDMSym`` is ``NDM`` whose hidden units are translated copies of each other."""
    n = 4
    hi = nk.hilbert.Spin(0.5, n)
    group = nk.graph.Chain(n).translation_group()
    perms = np.asarray(group)
    model = nkx.models.NDMSym(symmetries=group, alpha=alpha, beta=beta)

    states = np.asarray(hi.all_states())
    rows, cols = (
        np.repeat(states, len(states), axis=0),
        np.tile(states, (len(states), 1)),
    )
    x = jnp.asarray(np.concatenate([rows, cols], axis=-1))
    params = model.init(jax.random.key(0), x)
    noise = np.random.default_rng(0)
    params = jax.tree.map(
        lambda p: p + 0.3 * noise.normal(size=p.shape).astype(p.dtype), params
    )

    def dense(kernel):
        """Unit (f, g) reads the sites through permutation g: [n, features * n_symm]."""
        return np.asarray(kernel)[:, 0][:, perms].reshape(-1, n).T

    def tied(p):
        out = {}
        for name in ("PureSymm", "PureASymm"):
            out[name] = {
                "Dense": {
                    "kernel": dense(p[name]["Dense"]["kernel"]),
                    "bias": np.repeat(p[name]["Dense"]["bias"], len(perms)),
                },
                "visible_bias": np.full(n, p[name]["visible_bias"][0]),
            }
        out["Mixed"] = {
            "Symm": {"kernel": dense(p["Mixed"]["Symm"]["kernel"])},
            "ASymm": {"kernel": dense(p["Mixed"]["ASymm"]["kernel"])},
            "bias": np.repeat(p["Mixed"]["bias"], len(perms)),
        }
        return {"params": out}

    expected = nkx.models.NDM(alpha=alpha, beta=beta).apply(tied(params["params"]), x)
    check(model, params, x, expected)
    # A single configuration and extra batch axes are evaluated alike.
    log = model.clone(log_mode=True)
    np.testing.assert_allclose(log.apply(params, x[3]), np.log(expected[3]), rtol=1e-10)
    np.testing.assert_allclose(
        np.exp(log.apply(params, x.reshape(16, 16, -1))),
        expected.reshape(16, 16),
        rtol=1e-10,
    )

    rho = np.asarray(model.apply(params, x)).reshape(len(states), len(states))
    np.testing.assert_allclose(rho, rho.conj().T, rtol=1e-10)
    assert np.linalg.eigvalsh(rho).min() > -1e-10 * np.abs(rho).max()
    # Translating both configurations leaves the matrix element unchanged.
    shifted = np.concatenate([rows[:, perms[1]], cols[:, perms[1]]], axis=-1)
    np.testing.assert_allclose(
        model.apply(params, jnp.asarray(shifted)), rho.reshape(-1)
    )
