"""The density matrix of electrons from a purified PEPS, against full sums on small lattices."""

from itertools import product

import jax
import jax.numpy as jnp
import netket as nk
import numpy as np
import optax
import pytest
from netket.operator.fermion import create, destroy, number

from netketx.driver import VMC_Renyi
from netketx.driver.renyi_sr import renyi_sr
from netketx.models import FermionicPEPDO, enlarge
from netketx.observable import FreeEnergy
from netketx.peps.electrons import Electrons
from netketx.peps.fermions import PARITY, occupations
from netketx.sampler import MetropolisFermionicPEPDO, renyi_samplers
from netketx.vqs import MCMixedState
from netketx.vqs.mc_mixed_state.connected import connected_sum


def _model(L, D=4, chi=16, dtype=float, numbers=None):
    hilbert = nk.hilbert.SpinOrbitalFermions(
        L * L, s=1 / 2, n_fermions_per_spin=numbers
    )
    model = FermionicPEPDO(hilbert, D, chi, param_dtype=dtype)
    zeros = jnp.zeros((1, 4 * L * L))
    return hilbert, model, model.init(jax.random.key(0), zeros)


def _orbitals(n):
    """Configurations (samples, 2 L**2) of the states ``down + 2 up`` (samples, L**2)."""
    n = np.asarray(n).reshape(len(n), -1)
    return jnp.asarray(np.concatenate([n % 2, n // 2], axis=1))


def _operator(hilbert, L):
    """Different hopping on every bond and for every spin, with interactions and potentials."""
    values = iter(np.random.default_rng(0).normal(size=200).tolist())
    operator = 0.3
    for i, j in nk.graph.Grid([L, L], pbc=False).edges():
        for s in (-1, 1):
            hop = create(hilbert, i, s) @ destroy(hilbert, j, s)
            operator = operator + next(values) * (hop + hop.H)
    for i in range(L * L):
        pair = number(hilbert, i, -1) @ number(hilbert, i, 1)
        operator = operator + 2.0 * pair + next(values) * number(hilbert, i, 1)
    return operator


@pytest.mark.parametrize(
    ("L", "D", "chi", "dtype"),
    [(2, 4, 16, float), (2, 8, 64, complex), (3, 4, 16, float)],
)
def test_elements(L, D, chi, dtype):
    """Every element is the fermionic partial trace, with an ancilla before the electrons of its site."""
    _, model, variables = _model(L, D, chi, dtype)
    tensors = model.apply(variables, method=model.contracted_tensors)
    network = Electrons.build(tensors, 4 * D, 0)
    amplitudes = jax.jit(
        lambda n: jnp.exp(jax.lax.map(network.log_amplitude, n, batch_size=2048))
    )
    ancillas = np.array(list(product(range(4), repeat=L * L)))
    rng = np.random.default_rng(1)
    element = jax.jit(model.apply)
    for _ in range(3 if L == 2 else 1):
        s = rng.integers(0, 4, L * L)
        t = rng.permutation(s)
        charge = np.bitwise_xor.reduce(ancillas, axis=1) ^ np.bitwise_xor.reduce(s)
        k = ancillas[charge == 0]
        change = PARITY[s ^ t]
        sign = (-1.0) ** (PARITY[k] @ (np.cumsum(change) - change))
        psi, phi = (
            amplitudes(jnp.asarray(n + 4 * k).reshape(-1, L, L)) for n in (s, t)
        )
        expected = np.sum(sign * psi * phi.conj())
        # From row-major order of the sites to that of NetKet.
        for n in (s, t):
            down, up = n % 2, n // 2
            expected *= (-1) ** np.sum((np.cumsum(up) - up) * down)
        x = jnp.concatenate([_orbitals([s]), _orbitals([t])], axis=1)
        np.testing.assert_allclose(jnp.exp(element(variables, x))[0], expected)


@pytest.mark.parametrize(("L", "dtype"), [(2, float), (3, complex)])
def test_local_energy(L, dtype):
    """Without truncation the estimator is the sum over the connected configurations of NetKet."""
    hilbert, model, variables = _model(L, dtype=dtype)
    operator = _operator(hilbert, L)
    x = hilbert.random_state(jax.random.key(1), 4)
    connected, elements = operator.get_conn_padded(x)
    columns = jnp.broadcast_to(x[:, None], connected.shape)
    pairs = jnp.concatenate([connected, columns], axis=-1)
    log_element = jax.jit(model.apply)
    log_diagonal = log_element(variables, jnp.concatenate([x, x], axis=-1))
    ratios = jnp.exp(log_element(variables, pairs) - log_diagonal[:, None])
    kernel, terms = connected_sum(model, operator)
    expected = jnp.sum(elements * ratios, 1)
    found = jax.jit(kernel)(variables, x, terms)
    np.testing.assert_allclose(found, expected, rtol=1e-9)


def test_derivative():
    """The derivative of the local energy is that of the whole contraction."""
    hilbert, model, variables = _model(2)
    x = hilbert.random_state(jax.random.key(1), 2)
    kernel, terms = connected_sum(model, _operator(hilbert, 2))
    direction = {
        "params": {
            "tensors": jax.random.normal(
                jax.random.key(3), variables["params"]["tensors"].shape
            )
        }
    }

    @jax.jit
    def energy(step):
        moved = jax.tree.map(lambda a, b: a + step * b, variables, direction)
        return jnp.sum(kernel(moved, x, terms))

    difference = (energy(1e-5) - energy(-1e-5)) / 2e-5
    np.testing.assert_allclose(jax.grad(energy)(0.0), difference, rtol=1e-6)


def _mixed_state(n_samples, L=2, n_chains=128, numbers=None, **options):
    hilbert, model, variables = _model(L, numbers=numbers)
    space = nk.hilbert.DoubledHilbert(hilbert)
    sampler = MetropolisFermionicPEPDO(space, n_chains=n_chains)
    options = {"n_samples": n_samples, "n_samples_diag": n_samples, **options}
    return hilbert, MCMixedState(
        sampler, model, variables=variables, seed=1, sampler_seed=2, **options
    )


def _pairs_of_equal_numbers():
    """The pairs of states on 2x2 sites with equal numbers of electrons, and their positions."""
    states = np.array(list(product(range(4), repeat=4)))
    numbers = np.stack([(states % 2).sum(1), (states // 2).sum(1)], 1)
    first, second = np.nonzero((numbers[:, None] == numbers).all(-1))
    x = _orbitals(states)
    return first, second, jnp.concatenate([x[first], x[second]], axis=1)


@pytest.mark.parametrize("numbers", [None, (2, 1)])
@pytest.mark.parametrize("doubled", [True, False])
def test_sampler(doubled, numbers):
    """The samples follow ``|rho(s, t)|^2`` at equal numbers of electrons, and ``rho(s, s)``."""
    _, state = _mixed_state(128 * 40, numbers=numbers, n_discard_per_chain=8)
    first, second, pairs = _pairs_of_equal_numbers()
    if numbers is not None:
        # The down electrons come first.
        block = np.all(
            pairs[:, :8].reshape(-1, 2, 4).sum(2) == np.array(numbers), axis=1
        )
        first, second, pairs = first[block], second[block], pairs[block]
    if not doubled:
        same = first == second
        first, second, pairs = first[same], second[same], pairs[same]
    power = 2 if doubled else 1

    @jax.jit
    def log_probability(pairs):
        def one(pair):
            return power * state.model.apply(state.variables, pair).real

        return jax.lax.map(one, pairs, batch_size=256)

    exact = jnp.exp(log_probability(pairs))
    exact = np.asarray(exact / exact.sum())

    sampled = state if doubled else state.diagonal
    samples = sampled.samples
    n = np.asarray(occupations(samples)).reshape(-1, 1 + doubled, 4)
    codes = n @ 4 ** np.arange(4)[::-1]
    counts = np.zeros((256, 256))
    np.add.at(counts, (codes[:, 0], codes[:, -1]), 1)
    found = counts[first, second] / len(n)
    assert found.sum() == pytest.approx(1)
    noise = np.sum(np.sqrt(2 * exact / np.pi / len(n)))
    assert np.abs(found - exact).sum() < 2 * noise
    # The logarithms of the probabilities belong to the last samples.
    last = samples[:, -1]
    last = last if doubled else jnp.concatenate([last, last], axis=1)
    np.testing.assert_allclose(
        sampled.sampler_state.log_prob, log_probability(last), atol=1e-6
    )


@pytest.mark.parametrize("numbers", [None, (4, 3)])
@pytest.mark.parametrize("doubled", [True, False])
def test_probabilities_of_samples(doubled, numbers):
    """A sweep over several pairs per row knows the probabilities of the samples that it returns."""
    _, state = _mixed_state(64, 3, n_chains=64, numbers=numbers, n_discard_per_chain=0)
    sampled = state if doubled else state.diagonal
    # Few pairs of this state differ, so start from a permutation of the sites in s'.
    rng = np.random.default_rng(0)
    if numbers is None:
        s = rng.integers(0, 4, (64, 9))
    else:
        s = rng.permuted(np.tile([3, 3, 1, 1, 2, 0, 0, 0, 0], (64, 1)), axis=1)
    t = rng.permuted(s, axis=1) if doubled else s
    x = jnp.concatenate([_orbitals(s), _orbitals(t)], axis=1)[:, : 18 * (1 + doubled)]
    σ = sampled.sampler_state.σ
    sampled.sampler_state = sampled.sampler_state.replace(
        σ=jax.device_put(x.astype(σ.dtype), σ.sharding)
    )
    last = sampled.samples[:, -1]
    if doubled:
        assert np.mean(np.any(last[:, :18] != last[:, 18:], axis=1)) > 0.5
    last = last if doubled else jnp.concatenate([last, last], axis=1)
    values = jax.jit(state.model.apply)(state.variables, last).real
    np.testing.assert_allclose(
        sampled.sampler_state.log_prob, (2 if doubled else 1) * values, rtol=1e-9
    )


def test_enlarge():
    """The state of the smaller bond dimension stays when the new entries vanish, and they do not all start at zero."""
    _, small, variables = _model(2, 4, 16)
    _, large, fresh = _model(2, 8, 64)
    *_, pairs = _pairs_of_equal_numbers()
    pairs = pairs[::50]
    zeros = jax.tree.map(jnp.zeros_like, fresh["params"])
    padded = enlarge(small, variables["params"], large, zeros)
    np.testing.assert_allclose(
        jnp.exp(jax.jit(large.apply)({"params": padded}, pairs)),
        jnp.exp(jax.jit(small.apply)(variables, pairs)),
        rtol=1e-10,
        atol=1e-12,
    )
    grown = enlarge(small, variables["params"], large, fresh["params"])["tensors"]
    old = grown[..., :1, :1, :1, :1]
    np.testing.assert_array_equal(old, variables["params"]["tensors"])
    assert jnp.count_nonzero(grown) > jnp.count_nonzero(old)


def test_vanishing_elements():
    """Elements between different numbers of electrons, or of the identity, are zero and not NaN."""
    _, model, variables = _model(2)
    states = [[1, 0, 0, 0], [2, 0, 0, 0], [3, 0, 0, 0], [0, 1, 0, 0], [1, 1, 1, 0]]
    x = _orbitals(states)
    pairs = jnp.concatenate([jnp.repeat(x, 5, axis=0), jnp.tile(x, (5, 1))], axis=1)
    zero = np.ones((5, 5), bool)
    zero[np.diag_indices(5)] = zero[0, 3] = zero[3, 0] = False
    element = jax.jit(model.apply)
    logs = element(variables, pairs).reshape(5, 5)
    np.testing.assert_array_equal(jnp.exp(logs) == 0, zero)
    assert np.all(np.isfinite(logs[~zero]))

    def total(variables):
        return jnp.sum(jnp.exp(model.apply(variables, pairs)).real)

    assert np.all(np.isfinite(jax.jit(jax.grad(total))(variables)["params"]["tensors"]))
    identity = np.zeros((2, 2, 16, 4, 4, 4, 1, 1, 1, 1))
    identity[:, :, [0, 5, 10, 15], 0, 0, 0] = 1
    identity = {"params": {"tensors": jnp.asarray(identity)}}
    elements = jnp.exp(element(identity, pairs)).reshape(5, 5)
    np.testing.assert_allclose(elements, np.eye(5))


def test_entropy():
    """The entropy from independent samples of the diagonal is that of the density matrix of the pairs."""
    _, state = _mixed_state(
        128, n_samples_diag=128 * 48, n_discard_per_chain=8, chunk_size_entropy=256
    )
    first, second, pairs = _pairs_of_equal_numbers()
    log_element = jax.jit(
        lambda x: jax.lax.map(
            lambda pair: state.model.apply(state.variables, pair).real,
            x,
            batch_size=256,
        )
    )
    logs = log_element(pairs)
    log_trace = jax.scipy.special.logsumexp(logs[np.flatnonzero(first == second)])
    exact = 2 * log_trace - jax.scipy.special.logsumexp(2 * logs)
    entropy, _ = state.entropy()
    assert abs(entropy.mean - exact) < 5 * entropy.error_of_mean < 1


def test_driver():
    """``VMC_Renyi`` lowers the free energy, here from sums over all elements."""
    hilbert, state = _mixed_state(128, chunk_size_grad=32)
    assert state.diagonal.sampler.diagonal_of == state.model
    operator, beta = _operator(hilbert, 2), 1.0
    kernel, terms = connected_sum(state.model, operator)
    first, second, pairs = _pairs_of_equal_numbers()
    same = np.flatnonzero(first == second)

    @jax.jit
    def free_energy(variables):
        def log_element(pair):
            return state.model.apply(variables, pair).real

        logs = jax.lax.map(log_element, pairs, batch_size=256)
        log_trace = jax.scipy.special.logsumexp(logs[same])
        energies = kernel(variables, pairs[same, :8], terms).real
        energy = jnp.sum(jnp.exp(logs[same] - log_trace) * energies)
        return beta * energy + jax.scipy.special.logsumexp(2 * logs) - 2 * log_trace

    before = free_energy(state.variables)
    driver = VMC_Renyi(
        FreeEnergy(operator, beta=beta), optax.sgd(0.1), variational_state=state
    )
    driver.run(3, out=(), show_progress=False)
    assert free_energy(state.variables) < before - 0.03


def test_fixed_numbers():
    """With fixed numbers of electrons ``FermiHubbardJax`` and ``renyi_samplers`` give the means of this block."""
    hilbert = nk.hilbert.SpinOrbitalFermions(4, s=1 / 2, n_fermions_per_spin=(2, 1))
    graph = nk.graph.Grid([2, 2], pbc=False)
    hamiltonian = nk.operator.FermiHubbardJax(hilbert, graph=graph, t=1.0, U=8.0)
    total = nk.hilbert.SpinOrbitalFermions(4, s=1 / 2, n_fermions=3)
    with pytest.raises(ValueError, match="number of electrons"):
        MetropolisFermionicPEPDO(nk.hilbert.DoubledHilbert(total))
    pairs, diagonal = renyi_samplers(hilbert, graph, n_chains=256)
    state = MCMixedState(
        pairs,
        FermionicPEPDO(hilbert, 4, 16),
        sampler_diag=diagonal,
        n_samples=512,
        n_samples_diag=512,
        n_discard_per_chain=8,
        chunk_size=64,
        chunk_size_grad=32,
        seed=0,
        sampler_seed=1,
    )
    x = hilbert.all_states()
    n = len(x)
    every_pair = jnp.concatenate([jnp.repeat(x, n, 0), jnp.tile(x, (n, 1))], axis=1)
    log_element = jax.jit(state.model.apply)(state.variables, every_pair)
    rho = np.exp(np.asarray(log_element)).reshape(n, n)
    rho /= np.trace(rho)
    exact = np.trace(rho @ hamiltonian.to_dense()).real
    energy = state.expect(hamiltonian)
    assert abs(energy.mean.real - exact) < 5 * energy.error_of_mean

    driver = VMC_Renyi(
        FreeEnergy(hamiltonian, beta=1.0),
        optax.sgd(0.05),
        variational_state=state,
        preconditioner=renyi_sr(0.1),
    )
    driver.run(1, show_progress=False)
    assert not driver.preconditioner.info["solver_failed"]
