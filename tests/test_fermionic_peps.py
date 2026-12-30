"""Fermionic PEPS against NetKet's second-quantized Hubbard model."""

import jax
import jax.numpy as jnp
import netket as nk
import numpy as np
import pytest
from netket.operator.fermion import create, destroy, number
from scipy.sparse.linalg import expm_multiply

from netketx.driver import VMC_SR_PEPS
from netketx.models import FermionicPEPS
from netketx.operator import NetworkOperator
from netketx.peps import electron_terms
from netketx.peps.electrons import pack_sites
from netketx.peps.fermions import hopping, total_charge
from netketx.peps.projection import images, project
from netketx.peps.simple_update import product_state, simple_update
from netketx.sampler.fermionic_peps import MetropolisFermionicPEPS, sweep_electrons


def _state(L, electrons, D, c, group, dtype=float):
    hilbert = nk.hilbert.SpinOrbitalFermions(
        L * L, s=1 / 2, n_fermions_per_spin=electrons
    )
    model = FermionicPEPS(hilbert, D, c=c, group=group, param_dtype=dtype)
    x = hilbert.random_state(jax.random.key(1), 6)
    return hilbert, model, model.init(jax.random.key(0), x), x


def _hubbard(hilbert, L, t=1.3, U=5.0):
    graph = nk.graph.Grid([L, L], pbc=False)
    return nk.operator.FermiHubbardJax(hilbert, graph=graph, t=t, U=U)


def _extended(hilbert, L):
    """Different hopping on every bond and for every spin, potentials and interactions of all kinds."""
    values = iter(np.random.default_rng(0).normal(size=1000).tolist())
    operator = 0.7
    for i, j in nk.graph.Grid([L, L], pbc=False).edges():
        for s in (-1, 1):
            hop = create(hilbert, i, s) @ destroy(hilbert, j, s)
            operator = operator + next(values) * (hop + hop.H)
            for r in (-1, 1):
                pair = number(hilbert, i, s) @ number(hilbert, j, r)
                operator = operator + next(values) * pair
    for i in range(L * L):
        pair = number(hilbert, i, -1) @ number(hilbert, i, 1)
        operator = operator + next(values) * pair
        operator = operator + next(values) * number(hilbert, i, 1)
    return operator


@pytest.mark.parametrize(
    ("L", "electrons", "D", "c", "group", "dtype"),
    [
        (2, (1, 2), 4, 1, 2, float),
        (3, (4, 3), 2, 4, 2, float),
        (3, (4, 3), 4, 4, 4, float),
        (3, (3, 3), 4, 4, 4, complex),
    ],
)
def test_local_energy(L, electrons, D, c, group, dtype):
    """Without truncation the estimator is the sum over the connected configurations of NetKet."""
    hilbert, model, variables, x = _state(L, electrons, D, c, group, dtype)
    log_values = model.apply(variables, x)[:, None]
    network = model.apply(variables, method=model.network)
    for operator in (_hubbard(hilbert, L), _extended(hilbert, L)):
        connected, elements = operator.get_conn_padded(x)
        ratios = jnp.exp(model.apply(variables, connected) - log_values)
        energies = network.local_energies(x, electron_terms(operator))
        np.testing.assert_allclose(energies, jnp.sum(elements * ratios, 1), rtol=1e-9)


@pytest.mark.parametrize("dtype", [float, complex])
def test_boundary_dimension(dtype):
    """A larger boundary than an exact one leaves the amplitudes as they are."""
    _, model, variables, x = _state(3, (4, 3), 4, 4, 4, dtype)
    larger = model.clone(c=8).apply(variables, x)
    ratios = jnp.exp(model.apply(variables, x) - larger)
    np.testing.assert_allclose(ratios, 1, rtol=1e-9)


def test_terms():
    """Both forms of the Hubbard model of NetKet give the same terms, and others are refused."""
    L = 3
    hilbert = nk.hilbert.SpinOrbitalFermions(9, s=1 / 2, n_fermions_per_spin=(4, 3))
    edges = nk.graph.Grid([L, L], pbc=False).edges()

    def hop(i, j, s=1, r=1):
        return create(hilbert, i, s) @ destroy(hilbert, j, r)

    operator = sum(
        5.0 * number(hilbert, i, -1) @ number(hilbert, i, 1) for i in range(9)
    )
    for i, j in edges:
        for s in (-1, 1):
            operator = operator - 1.3 * (hop(i, j, s, s) + hop(j, i, s, s))
    x = hilbert.random_state(jax.random.key(0), 5)
    a, b = electron_terms(operator), electron_terms(_hubbard(hilbert, L))
    np.testing.assert_allclose(a.rows, b.rows)
    np.testing.assert_allclose(a.columns, b.columns)
    for terms in (a, b):
        double = jnp.sum(x[:, :9] * x[:, 9:], axis=1)
        n = (x[:, :9] + 2 * x[:, 9:]).reshape(-1, L, L)
        np.testing.assert_allclose(jax.vmap(terms.diagonal)(n), 5 * double)
    refused = [
        hop(0, 4) + hop(4, 0),  # a diagonal of the lattice
        hop(0, 1, 1, -1) + hop(1, 0, -1, 1),
        hop(0, 1) - hop(1, 0),
        1j * (hop(0, 1) - hop(1, 0)),
        hop(0, 1) @ hop(3, 4),
        nk.operator.spin.sigmaz(nk.hilbert.Spin(0.5, 4), 0),
    ]
    for other in refused:
        with pytest.raises(NotImplementedError):
            electron_terms(other)


@pytest.mark.parametrize("chunk_size", [None, 8])
def test_driver(chunk_size):
    """A step from the environments is that of NetKet from the Jacobian of the parameters."""
    L = 3
    hilbert, model, variables, _ = _state(L, (4, 3), 4, 4, 4)
    sampler = MetropolisFermionicPEPS(hilbert, n_chains=16)
    operator = _hubbard(hilbert, L)
    updates = []
    for driver, H in (
        (VMC_SR_PEPS, NetworkOperator(operator)),
        (nk.driver.VMC_SR, operator),
    ):
        state = nk.vqs.MCState(
            sampler, model, variables=variables, n_samples=32, seed=1
        )
        state.chunk_size = chunk_size
        run = driver(H, nk.optimizer.Sgd(0.1), diag_shift=0.01, variational_state=state)
        run.run(1, show_progress=False)
        updates.append((state.parameters["tensors"], run._loss_stats.mean))
    np.testing.assert_allclose(updates[0][1], updates[1][1], rtol=1e-9)
    np.testing.assert_allclose(updates[0][0], updates[1][0], rtol=1e-6, atol=1e-8)


def test_derivative():
    """The environments are the derivatives of the exact contraction."""
    _, model, variables, x = _state(3, (4, 3), 4, 4, 4)
    n = model.labels(x)[0]
    network = model.apply(variables, method=model.network)
    tensors = model.apply(variables, method=model.site_tensors)
    direction = tensors * jax.random.normal(jax.random.key(5), tensors.shape)
    step = 1e-5

    def value(sign):
        moved = network.build(
            tensors + sign * step * direction, network.chi, model.total
        )
        return moved.log_amplitude(n).real

    y, x_ = jnp.indices(n.shape)
    derivative = network.log_derivative(n)[1]
    slope = jnp.sum(derivative * direction[y, x_, n])
    np.testing.assert_allclose(slope, (value(1) - value(-1)) / (2 * step), rtol=1e-6)


def test_sampler():
    """Frequencies of the sweeps against the exact probabilities."""
    hilbert, model, variables, _ = _state(2, (1, 1), 4, 1, 4)
    sampler = MetropolisFermionicPEPS(hilbert, n_chains=512, sweep_size=2)
    state = nk.vqs.MCState(
        sampler, model, variables=variables, n_samples=512 * 40, n_discard_per_chain=20
    )
    index = hilbert.states_to_numbers(state.samples.reshape(-1, hilbert.size))
    frequencies = np.bincount(index, minlength=hilbert.n_states) / len(index)
    exact = np.exp(2 * model.apply(variables, hilbert.all_states()).real)
    np.testing.assert_allclose(frequencies, exact / exact.sum(), atol=0.02)


def test_moves_of_second_neighbours():
    """The moves of two sites along a column, with the charge of the site between them, keep the distribution."""
    chains, sweeps = 512, 90
    hilbert, model, variables, _ = _state(3, (2, 1), 4, 4, 4)
    network = model.apply(variables, method=model.network)
    x = hilbert.random_state(jax.random.key(2), chains)

    @jax.jit
    def run(n, key):
        def sweep(n, key):
            keys = jax.random.split(key, chains)
            new = jax.vmap(lambda n, k: sweep_electrons(network, n, k, second=True)[0])
            n = new(n, keys)
            return n, n

        return jax.lax.scan(sweep, n, jax.random.split(key, sweeps))[1]

    n = np.asarray(run(model.labels(x), jax.random.key(3)))[30:]
    basis = hilbert.all_states()
    weights = np.exp(2 * model.apply(variables, basis).real)
    # Density of every state on every site.
    exact = np.eye(4)[np.asarray(model.labels(basis))]
    exact = np.tensordot(weights / weights.sum(), exact, 1)
    np.testing.assert_allclose(np.eye(4)[n].mean((0, 1)), exact, atol=0.02)


def test_projection():
    """The local energy of a projected state is that of its amplitudes in NetKet."""
    L = 3
    hilbert, model, variables, x = _state(L, (3, 3), 4, 4, 4)
    operator = _hubbard(hilbert, L)
    terms = electron_terms(operator)

    @jax.jit
    @jax.vmap
    def values(x):
        moved, signs = images(x)
        return model.apply(variables, moved), signs

    def amplitudes(x):
        logs, signs = values(x)
        ratio, _ = jax.vmap(project, (0, None, 0, None))(logs, 0.0, signs, L)
        return ratio * jnp.exp(logs[:, :1])

    x = x[:2]
    connected, elements = operator.get_conn_padded(x)
    count = connected.shape[1]
    images_of_connected = amplitudes(connected.reshape(-1, x.shape[1]))
    expected = jnp.einsum(
        "xc,xcr->xr", elements, images_of_connected.reshape(len(x), count, -1)
    )
    network = model.apply(variables, method=model.network)
    moved, signs = jax.vmap(images)(x)
    energies = jax.vmap(jax.vmap(lambda n: network.local_energy(n, terms)))(
        jax.vmap(model.labels)(moved)
    )
    logs, _ = values(x)
    ratio, energy = jax.vmap(project, (0, 0, 0, None))(logs, energies, signs, L)
    np.testing.assert_allclose(
        energy * ratio * jnp.exp(logs[:, :1]), expected, rtol=1e-8, atol=1e-10
    )


def _check_short_time(terms, D, U, **options):
    """Two short time steps against the exact evolution of one configuration.

    ``terms`` adds to the interaction, from a function for the hopping between two sites.
    """
    L, tau, electrons = 3, 0.005, (2, 2)
    start = np.array([[1, 0, 2], [0, 3, 0], [0, 0, 0]])  # down + 2 up
    total = total_charge(*electrons, 4)
    hilbert, model, _, _ = _state(L, electrons, D, 2, 4)
    tensors, _ = simple_update(
        L,
        D,
        U=U,
        mu=0.0,
        steps=((tau, 2),),
        total=total,
        start=product_state(start, D),
        **options,
    )
    packed = jnp.asarray(pack_sites(tensors, total, 4))
    basis = hilbert.all_states()
    logs = jax.lax.map(
        lambda x: model.apply({"params": {"tensors": packed}}, x[None])[0],
        basis,
        batch_size=81,
    )

    def hop(i, j):
        one = sum(create(hilbert, i, s) @ destroy(hilbert, j, s) for s in (-1, 1))
        return one + one.H

    H = terms(hop)
    for i in range(L * L):
        H = H + U * number(hilbert, i, -1) @ number(hilbert, i, 1)
    first = np.concatenate([start.reshape(-1) % 2, start.reshape(-1) // 2])
    before = np.zeros(len(basis))
    before[hilbert.states_to_numbers(first)] = 1
    exact = expm_multiply(-2 * tau * H.to_sparse().real, before)
    found = np.exp(np.asarray(logs)).real
    found *= np.sign(found @ exact) / np.linalg.norm(found)
    exact /= np.linalg.norm(exact)
    moved = np.linalg.norm(exact * (before == 0))
    assert np.linalg.norm(found - exact) < 0.01 * moved


def test_diagonal_hopping():
    diagonal = {(1, 1): 0.8, (1, -1): 0.5}

    def terms(hop):
        H = 0.0
        for (dy, dx), t in {(0, 1): 1.0, (1, 0): 1.0, **diagonal}.items():
            for y, x in np.ndindex(3 - dy, 3):
                if 0 <= x + dx < 3:
                    H = H - t * hop(3 * y + x, 3 * (y + dy) + x + dx)
        return H

    _check_short_time(terms, 12, 6.0, diagonal=tuple(diagonal.values()))


def test_triples():
    """A Hamiltonian on three sites of a column, ``h12 h23 + h23 h12`` with the hopping ``h``."""
    h = hopping().reshape(16, 16)
    first, second = np.kron(h, np.eye(4)), np.kron(np.eye(4), h)
    triple = first @ second + second @ first

    def terms(hop):
        H = 0.0
        for i in range(9):
            if i % 3 < 2:
                H = H - hop(i, i + 1)
        for x in range(3):
            up, down = hop(x, x + 3), hop(x + 3, x + 6)
            H = H + 0.4 * (up @ down + down @ up)
        return H

    # The middle sites are in the odd row.
    triples = np.array([np.zeros((64, 64)), 0.4 * triple])
    _check_short_time(terms, 8, 6.0, t=(1.0, 0.0), triples=triples)
