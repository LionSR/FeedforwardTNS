"""Amplitudes and local energies from reused boundary environments against full PEPS contractions."""

from functools import partial

import jax
import jax.flatten_util
import jax.numpy as jnp
import netket as nk
import netket.experimental as nkx
import numpy as np
import optax
import pytest
from jax.nn.initializers import normal

from netketx.driver import TDVP_PEPS, VMC_SR_PEPS, peps_sr
from netketx.models import (
    PEPDOOpenExact,
    PEPDOOpenSketched,
    PEPSOpenExact,
    PEPSOpenRotated,
    PEPSOpenSketched,
)
from netketx.operator import NetworkOperator, chiral_spin_liquid
from netketx.peps import (
    Ket,
    local_energy,
    local_energy_and_derivative,
    patch_terms,
)
from netketx.peps.gauge import site_norms
from netketx.peps.kernels import einsum, triton
from netketx.sampler import MetropolisPEPS
from netketx.vqs import MCMixedState

SAMPLES = 3


def _random_peps(L, D, dtype=jnp.float64, hilbert=None):
    """A PEPS far from the identity initialisation, and its site tensors."""
    hilbert = hilbert or nk.hilbert.Spin(0.5, L * L)
    model = PEPSOpenExact(
        hilbert=hilbert, bond_dim=D, kernel_init=normal(0.5), param_dtype=dtype
    )
    samples = hilbert.random_state(jax.random.key(1), SAMPLES)
    variables = model.init(jax.random.key(0), samples)
    tensors = model.apply(variables, method=model.site_tensors)
    qn = hilbert.states_to_local_indices(samples).reshape(-1, L, L)
    return hilbert, model, variables, tensors, samples, qn


@pytest.mark.parametrize(
    ("dtype", "contraction_dtype", "rtol"),
    [
        (jnp.float64, None, 1e-9),
        (jnp.complex128, None, 1e-9),
        (jnp.float64, jnp.float32, 1e-3),
    ],
)
def test_sketched_amplitude_and_gradient(dtype, contraction_dtype, rtol):
    """Without truncation ln(psi) and its derivatives are those of the exact contraction."""
    L, D = 4, 2
    hilbert, exact, variables, _, samples, _ = _random_peps(L, D, dtype)
    exact = exact.copy(log_mode=True)
    sketched = PEPSOpenSketched(
        hilbert,
        D,
        c=D ** (L - 2),
        param_dtype=dtype,
        log_mode=True,
        contraction_dtype=contraction_dtype,
    )
    _compare_derivatives(exact, sketched, variables, samples, rtol)


def test_rotated_amplitude_is_invariant():
    L = 4
    hilbert = nk.hilbert.Spin(0.5, L * L)
    x = hilbert.random_state(jax.random.key(0), SAMPLES)
    model = PEPSOpenRotated(hilbert, 2, c=4, kernel_init=normal(0.3))
    rotated = jnp.rot90(x.reshape(-1, L, L), axes=(1, 2)).reshape(-1, L * L)
    amplitudes, variables = model.init_with_output(jax.random.key(1), x)
    np.testing.assert_allclose(model.apply(variables, rotated), amplitudes, rtol=1e-10)


@pytest.mark.parametrize("dtype", [jnp.float64, jnp.complex128])
def test_sketched_density_matrix_and_gradient(dtype):
    """The elements of a PEPDO and their derivatives are those of the exact contraction."""
    L, D, K = 4, 2, 3
    hilbert = nk.hilbert.Spin(0.5, L * L)
    options = dict(kernel_init=normal(0.5), param_dtype=dtype, log_mode=True)
    exact = PEPDOOpenExact(hilbert, D, K, **options)
    pairs = nk.hilbert.DoubledHilbert(hilbert).random_state(jax.random.key(1), SAMPLES)
    variables = exact.init(jax.random.key(0), pairs)
    sketched = PEPDOOpenSketched(hilbert, D, K, c=4, **options)
    _compare_derivatives(exact, sketched, variables, pairs, 1e-8)


def _purified_chain(dtype=jnp.float64, D=2):
    """A Heisenberg model on 2x2 spins with one ancilla each, and a PEPS for the purification."""
    hilbert = nk.hilbert.Fock(n_max=3, N=4)
    pauli = np.array([[[0, 1], [1, 0]], [[0, -1j], [1j, 0]], [[1, 0], [0, -1]]]) / 2
    # The sign of the exchange on one sublattice makes the bond real and non-positive.
    spin = [np.kron(p, np.eye(2)) for p in pauli]
    bond = sum(c * np.kron(p, p) for c, p in zip((-1, -1, 1), spin)).real
    graph = nk.graph.Grid([2, 2], pbc=False)
    operator = nk.operator.LocalOperator(
        hilbert, [bond] * graph.n_edges, [list(edge) for edge in graph.edges()]
    )
    model = PEPSOpenSketched(
        hilbert, D, c=4, log_mode=True, param_dtype=dtype, kernel_init=normal(0.3)
    )
    return hilbert, operator, model


@pytest.mark.parametrize("dtype", [jnp.float64, jnp.complex128])
def test_balanced_tensors_give_the_same_state(dtype):
    """Balancing keeps the state, equalizes the norms and changes almost nothing the second time."""
    hilbert = nk.hilbert.Spin(0.5, 9)
    model = PEPSOpenSketched(
        hilbert, 3, c=6, log_mode=True, param_dtype=dtype, kernel_init=normal(0.4)
    )
    samples = hilbert.random_state(jax.random.key(1), 5)
    parameters = model.init(jax.random.key(0), samples)["params"]
    balanced = peps_sr._balanced(model, parameters, 20, parameters)
    before, after = (
        model.apply({"params": p}, samples) for p in (parameters, balanced)
    )
    # The state is the same up to its scale, which changes with the norm of the sites.
    ratio = jnp.exp(after - before)
    np.testing.assert_allclose(ratio, ratio[0].real, rtol=1e-8)
    again = peps_sr._balanced(model, balanced, 1, balanced)
    jax.tree.map(
        lambda a, b: np.testing.assert_allclose(a, b, atol=1e-3), again, balanced
    )
    tensors = model.apply({"params": balanced}, method=model.site_tensors)
    norms = jnp.linalg.norm(tensors.reshape(9, -1), axis=1)
    np.testing.assert_allclose(norms, norms[0], rtol=1e-8)
    # The bond between the first two sites of the upper row.
    left = jnp.moveaxis(tensors[0, 0], 3, 0).reshape(3, -1)
    right = jnp.moveaxis(tensors[0, 1], 2, 0).reshape(3, -1)
    gram = left @ left.conj().T
    np.testing.assert_allclose(
        right.conj() @ right.T, gram, atol=1e-5 * jnp.abs(gram).max()
    )


def test_a_weight_counts_a_sample_again():
    """A sample of weight 2 gives the update of the same sample drawn twice."""
    hilbert = nk.hilbert.Spin(0.5, 9)
    # The model returns the amplitude and not its logarithm.
    model = PEPSOpenSketched(hilbert, 2, c=4, kernel_init=normal(0.3))
    samples = hilbert.random_state(jax.random.key(1), 6)
    parameters = model.init(jax.random.key(0), samples)["params"]
    log_psi = peps_sr.sampled_log_amplitudes(model, parameters, samples)
    psi = model.apply({"params": parameters}, samples)
    np.testing.assert_allclose(jnp.exp(log_psi), psi, rtol=1e-6)
    values = jax.random.normal(jax.random.key(2), (6,))
    weights = jnp.array([1, 2, 1, 1, 2, 1])

    def update(rows, weights=None):
        _, environments = peps_sr.sampled_environments(model, parameters, samples[rows])
        return peps_sr.sampled_srt(
            model,
            values[rows],
            environments,
            parameters,
            samples[rows],
            diag_shift=0.01,
            solver_fn=nk.optimizer.solver.cholesky,
            weights=weights,
        )[0]

    jax.tree.map(
        partial(np.testing.assert_allclose, rtol=1e-6, atol=1e-10),
        update(jnp.arange(6), weights),
        update(jnp.repeat(jnp.arange(6), weights)),
    )


@pytest.mark.parametrize("dtype", [jnp.float64, jnp.complex128])
def test_penalty_on_the_cancellation(dtype):
    """The penalty adds its exact gradient to the force, also if ``max_change`` scales the update."""
    shift, weight = 0.01, 0.3
    hilbert, _, model = _purified_chain(dtype)
    states = jnp.asarray(hilbert.all_states())
    parameters = model.init(jax.random.key(0), states[:1])["params"]
    flat, unravel = jax.flatten_util.ravel_pytree(parameters)

    def log_psi(v):
        return model.apply({"params": unravel(v)}, states)

    def penalty(v):
        tensors = model.apply({"params": unravel(v)}, method=model.site_tensors)
        size = jnp.sum(jnp.abs(jnp.exp(log_psi(v))) ** 2)
        return 2 * jnp.sum(jnp.log(site_norms(tensors))) - jnp.log(size)

    p = jax.nn.softmax(2 * log_psi(flat).real)
    holomorphic = dtype == jnp.complex128
    jacobian = jax.jacfwd(log_psi, holomorphic=holomorphic)(flat)
    jacobian = jnp.sqrt(p)[:, None] * (jacobian - p @ jacobian)
    metric = jacobian.conj().T @ jacobian + shift * jnp.eye(len(flat))
    values = jax.random.normal(jax.random.key(1), (len(states),))
    _, environments = peps_sr.sampled_environments(model, parameters, states)

    def update(**options):
        out = peps_sr.sampled_srt(
            model,
            values,
            environments,
            parameters,
            states,
            diag_shift=shift,
            solver_fn=nk.optimizer.solver.cholesky,
            weights=p * len(p),
            **options,
        )[0]
        return jax.flatten_util.ravel_pytree(out)[0]

    plain, new = update(), update(cancellation=weight)
    expected = weight * jax.grad(penalty)(flat).conj()
    np.testing.assert_allclose(metric @ (new - plain), expected, atol=1e-6)
    limited = update(cancellation=weight, max_change=0.1)
    np.testing.assert_allclose(jnp.linalg.norm(jacobian @ limited), 0.1, rtol=1e-6)
    np.testing.assert_allclose(
        limited * jnp.vdot(new, new), new * jnp.vdot(new, limited), atol=1e-6
    )


def _compare_derivatives(exact, sketched, variables, samples, rtol):
    """Values, directional derivatives and cotangents of two models agree."""
    direction = jax.tree.map(jnp.ones_like, variables)
    results = []
    for model in (exact, sketched):

        def value(v, model=model):
            return jnp.exp(model.apply(v, samples))

        out, change = jax.jvp(value, (variables,), (direction,))
        _, pullback = jax.vjp(value, variables)
        results.append((out, change, pullback(jnp.ones_like(out))))
    jax.tree.map(
        lambda a, b: np.testing.assert_allclose(
            a, b, rtol=rtol, atol=rtol * float(jnp.max(jnp.abs(b)))
        ),
        results[1],
        results[0],
    )


def test_truncated_gradient_converges():
    """Below the exact boundary bond dimension the gradient approaches the exact one."""
    L, D = 6, 2
    hilbert, exact, variables, _, samples, _ = _random_peps(L, D)

    def gradient(model):
        def total(v):
            return jnp.sum(jnp.log(jnp.abs(model.apply(v, samples))))

        return jax.flatten_util.ravel_pytree(jax.grad(total)(variables))[0]

    reference = gradient(exact)
    errors = [
        float(jnp.linalg.norm(gradient(PEPSOpenSketched(hilbert, D, c=c)) - reference))
        for c in (1, 2, 4)
    ]
    assert errors[2] < 1e-7 * float(jnp.linalg.norm(reference))
    assert errors == sorted(errors, reverse=True)


@pytest.mark.parametrize(
    "name",
    ["heisenberg", "j1-j2", "ising", "chiral", "diagonal", "purified", "12 states"],
)
def test_local_energy_matches_connected_configurations(name):
    """Contracting the local terms with patch amplitudes equals the sum over connected configurations."""
    L, D = 4, 2
    hilbert, model, variables, tensors, samples, qn = _random_peps(
        L,
        D,
        jnp.complex128 if name == "chiral" else jnp.float64,
        {
            "purified": nk.hilbert.Fock(n_max=3, N=L * L),
            "12 states": nk.hilbert.Fock(n_max=11, N=L * L),
        }.get(name),
    )
    graph = nk.graph.Square(L, pbc=False)
    if name == "heisenberg":
        operator = nk.operator.Heisenberg(hilbert, graph)
    elif name == "j1-j2":
        graph = nk.graph.Square(L, max_neighbor_order=2, pbc=False)
        operator = nk.operator.Heisenberg(hilbert, graph, J=[1.0, 0.5])
    elif name == "chiral":
        operator = chiral_spin_liquid(L)[0]
    elif name == "diagonal":
        diagonals = [(i, i + L + 1) for i in (0, 5, 10)]
        operator = nk.operator.Heisenberg(hilbert, nk.graph.Graph(diagonals, L * L))
    elif name == "purified":
        # Terms on the spins alone, whose ancillas are the last bit of the states.
        rng = np.random.default_rng(0)
        graph = nk.graph.Square(L, max_neighbor_order=2, pbc=False)
        one = np.kron(rng.normal(size=(2, 2)), np.eye(2))
        pair = np.einsum(
            "abcd,ij,kl->aibkcjdl", rng.normal(size=(2,) * 4), *[np.eye(2)] * 2
        )
        operator = nk.operator.LocalOperator(
            hilbert,
            [one] * L**2 + [pair.reshape(16, 16)] * graph.n_edges,
            [[i] for i in range(L**2)] + [list(edge) for edge in graph.edges()],
        )
    elif name == "12 states":
        # The labels of a pair do not fit into the eight bits of the samples.
        pair = np.random.default_rng(0).normal(size=(144, 144))
        operator = nk.operator.LocalOperator(
            hilbert, [pair] * graph.n_edges, [list(edge) for edge in graph.edges()]
        )
    else:
        operator = nk.operator.Ising(hilbert, graph, h=3.0)

    terms = patch_terms(operator, L)
    assert (terms.coupled is not None) == (name == "purified")
    network = Ket.build(tensors, D ** (L - 1))
    energies = jax.vmap(lambda q: local_energy(network, q, terms))(qn)

    connected, elements = operator.get_conn_padded(samples)
    ratios = (
        model.apply(variables, connected) / model.apply(variables, samples)[:, None]
    )
    expected = jnp.sum(elements * ratios, axis=-1)
    np.testing.assert_allclose(energies, expected, rtol=1e-8)
    both = jax.vmap(lambda q: local_energy_and_derivative(network, q, terms))
    np.testing.assert_allclose(both(qn)[0], expected, rtol=1e-8)


@pytest.mark.parametrize("L", [3, 5])
def test_local_energy_of_an_exact_peps_on_odd_lattices(L):
    """The boundary of an exact PEPS on 5 x 5 sites is narrower than some of the blocks it truncates."""
    hilbert, model, variables, _, samples, qn = _random_peps(L, 2)
    network = model.apply(variables, method=model.network)
    states = qn.reshape(SAMPLES, -1)
    graph = nk.graph.Square(L, pbc=False)
    operator = nk.operator.Heisenberg(hilbert, graph) + 2.5
    connected, elements = operator.get_conn_padded(samples)
    amplitudes = model.apply(variables, samples)[:, None]
    ratios = model.apply(variables, connected) / amplitudes
    np.testing.assert_allclose(
        network.local_energies(states, patch_terms(operator, L)),
        jnp.sum(elements * ratios, axis=-1),
        rtol=1e-8,
    )
    constant = nk.operator.LocalOperator(hilbert, constant=1.5)
    np.testing.assert_allclose(
        network.local_energies(states, patch_terms(constant, L)), 1.5
    )


def test_patch_terms_reject_distant_sites():
    hilbert = nk.hilbert.Spin(0.5, 16)
    distant = nk.operator.spin.sigmaz(hilbert, 0) @ nk.operator.spin.sigmaz(hilbert, 10)
    with pytest.raises(NotImplementedError):
        patch_terms(distant, 4)
    wrapped = nk.operator.spin.sigmaz(hilbert, 3) @ nk.operator.spin.sigmaz(hilbert, 4)
    with pytest.raises(NotImplementedError):
        patch_terms(wrapped, 4)
    σx = [nk.operator.spin.sigmax(hilbert, i) for i in (0, 1, 4)]
    with pytest.raises(NotImplementedError, match="three sites"):
        patch_terms(σx[0] @ σx[1] @ σx[2], 4)


@pytest.mark.parametrize("chunk_size", [None, 8])
def test_network_operator_in_a_variational_state(chunk_size):
    """NetKet gives the same energy and SR step for an operator and its form for a tensor network."""
    L, D = 4, 2
    hilbert = nk.hilbert.Spin(0.5, L * L, total_sz=0)
    graph = nk.graph.Square(L, pbc=False)
    operator = nk.operator.Heisenberg(hilbert, graph) + 0.5
    model = PEPSOpenSketched(hilbert, D, c=4, kernel_init=normal(0.3), log_mode=True)
    states = []
    for form in (operator, NetworkOperator(operator)):
        sampler = nk.sampler.MetropolisExchange(hilbert, graph=graph, n_chains=16)
        state = nk.vqs.MCState(
            sampler, model, n_samples=32, seed=0, sampler_seed=1, chunk_size=chunk_size
        )
        energy = state.expect(form).mean
        nk.driver.VMC_SR(
            form, optax.sgd(0.05), diag_shift=0.01, variational_state=state
        ).run(1, out=None, show_progress=False)
        states.append((energy, state.parameters))
    jax.tree.map(
        lambda a, b: np.testing.assert_allclose(a, b, rtol=1e-6, atol=1e-8), *states
    )


@pytest.mark.parametrize(("exchange", "chi"), [(True, None), (False, 6)])
def test_sampler_reproduces_the_distribution(exchange, chi):
    """Correlations of independent chains agree with the sum over all states."""
    L, D = 4, 2
    hilbert = nk.hilbert.Spin(0.5, L * L, total_sz=0 if exchange else None)
    model = PEPSOpenSketched(hilbert, D, c=4, kernel_init=normal(0.5), log_mode=True)
    states = hilbert.all_states()
    variables = model.init(jax.random.key(3), states[:1])
    log_ψ = jax.lax.map(
        lambda x: model.apply(variables, x[None])[0].real, states, batch_size=4096
    )
    power = 2 if exchange else 1
    p = np.asarray(jax.nn.softmax(power * log_ψ))

    chains = 2048
    sampler = MetropolisPEPS(
        hilbert,
        exchange=exchange,
        chi=chi,
        n_chains=chains,
        machine_pow=power,
        chunk_size=128,
    )
    assert sampler.chunk_size == 128
    state = nk.vqs.MCState(
        sampler, model, variables=variables, n_samples=chains, n_discard_per_chain=30
    )
    samples = np.asarray(state.samples).reshape(chains, -1)

    def pairs(x):
        x = np.asarray(x, float)
        i, j = np.triu_indices(L * L, 1)
        return np.concatenate([x, x[:, i] * x[:, j]], axis=1)

    exact = p @ pairs(states)
    found = pairs(samples)
    error = np.sqrt((p @ pairs(states) ** 2 - exact**2) / chains)
    deviation = (found.mean(axis=0) - exact) / error
    assert np.abs(deviation).max() < 5
    assert np.sqrt(np.mean(deviation**2)) < 1.5
    assert 0.05 < state.sampler_state.acceptance < 1
    # The last sweep also gives the amplitudes.
    log_prob = power * model.apply(variables, samples).real
    np.testing.assert_allclose(state.sampler_state.log_prob, log_prob, atol=1e-6)


def test_samplers_of_a_density_matrix():
    """The pairs follow |rho(s, s')|^2, and the diagonal, drawn from the purification, rho(s, s)."""
    L, chains = 3, 2048
    hilbert = nk.hilbert.Spin(0.5, L * L, total_sz=0.5)
    model = PEPDOOpenSketched(hilbert, 2, 3, kernel_init=normal(0.4), log_mode=True)
    states = np.asarray(hilbert.all_states())
    n = len(states)
    pairs = np.concatenate([np.repeat(states, n, 0), np.tile(states, (n, 1))], axis=1)
    variables = model.init(jax.random.key(0), pairs[:1])
    log_ρ = np.asarray(
        jax.lax.map(
            lambda x: model.apply(variables, x[None])[0], pairs, batch_size=1024
        )
    )
    state = MCMixedState(
        MetropolisPEPS(nk.hilbert.DoubledHilbert(hilbert), n_chains=chains),
        model,
        variables=variables,
        n_samples=chains,
        n_samples_diag=chains,
        n_discard_per_chain=30,
        n_discard_per_chain_diag=30,
    )

    def products(x):
        x = np.asarray(x, np.float32).reshape(-1, x.shape[-1])
        i, j = np.triu_indices(x.shape[1], 1)
        return x[:, i] * x[:, j]

    diagonal = log_ρ.reshape(n, n).diagonal().real
    for samples, support, log_p in (
        (state.samples, pairs, 2 * log_ρ.real),
        (state.diagonal.samples, states, diagonal),
    ):
        p = np.asarray(jax.nn.softmax(log_p))
        exact = p @ products(support)
        error = np.sqrt((p @ products(support) ** 2 - exact**2) / chains)
        deviation = (products(samples).mean(axis=0) - exact) / error
        assert np.abs(deviation).max() < 5
        assert np.sqrt(np.mean(deviation**2)) < 1.5


def test_sampler_of_many_local_states():
    """The label of a pair of 12 local states does not fit into the ``int8`` of the samples."""
    L, chains = 3, 4096
    hilbert = nk.hilbert.Fock(11, L * L)
    model = PEPDOOpenSketched(hilbert, 1, 2, kernel_init=normal(0.5), log_mode=True)
    # Without bonds the sites are independent: vary the first pair alone.
    pairs = np.zeros((144, 2 * L * L), np.int8)
    pairs[:, 0], pairs[:, L * L] = np.divmod(np.arange(144), 12)
    variables = model.init(jax.random.key(0), pairs[:1])
    p = np.asarray(jax.nn.softmax(2 * model.apply(variables, pairs).real))
    sampler = MetropolisPEPS(
        nk.hilbert.DoubledHilbert(hilbert),
        exchange=False,
        n_chains=chains,
        sweep_size=1,
        dtype=np.int8,
        chunk_size=256,  # 144**2 amplitudes for every pair of every chain
    )
    state = sampler.init_state(model, variables, seed=1)
    # Every pass draws independent sites from their distribution, so there is nothing to wait for.
    samples, _ = sampler.sample(model, variables, state=state, chain_length=2)
    last = np.asarray(samples[:, -1]).astype(int)
    found = np.bincount(12 * last[:, 0] + last[:, L * L], minlength=144) / chains
    assert np.abs(found - p).sum() < 1.5 * np.sqrt(2 * p / (np.pi * chains)).sum()


@pytest.mark.parametrize("dtype", [jnp.float64, jnp.complex128])
@pytest.mark.parametrize("options", [{}, {"momentum": 0.8, "proj_reg": 1.0}])
@pytest.mark.parametrize("family", [PEPSOpenSketched, PEPSOpenRotated])
def test_sampled_jacobian_gives_the_update_of_netket(family, dtype, options):
    """Two steps, so that the momentum enters."""
    L, D = 4, 2
    hilbert = nk.hilbert.Spin(0.5, L * L, total_sz=0)
    graph = nk.graph.Square(L, pbc=False)
    operator = nk.operator.Heisenberg(hilbert, graph)
    model = family(
        hilbert, D, c=4, kernel_init=normal(0.3), param_dtype=dtype, log_mode=True
    )
    if dtype == jnp.complex128 and options:
        options = {"momentum": 0.8}
    results, averages = [], []
    for driver in (nk.driver.VMC_SR, VMC_SR_PEPS):
        sampler = nk.sampler.MetropolisExchange(hilbert, graph=graph, n_chains=16)
        state = nk.vqs.MCState(sampler, model, n_samples=32, seed=0, sampler_seed=1)
        log = nk.logging.RuntimeLog()
        driver(
            operator if driver is nk.driver.VMC_SR else NetworkOperator(operator),
            optax.sgd(0.02),
            diag_shift=0.01,
            variational_state=state,
            **options,
        ).run(2, out=log, show_progress=False)
        results.append(state.parameters)
        averages.append(log.data["Energy_ema"]["Mean"])
    jax.tree.map(
        lambda a, b: np.testing.assert_allclose(a, b, rtol=1e-6, atol=1e-8), *results
    )
    np.testing.assert_allclose(*averages, rtol=1e-6)


@pytest.mark.parametrize(("dtype", "propagation"), [(float, "imag"), (complex, "real")])
def test_time_evolution_agrees_with_netket(dtype, propagation):
    """One step of an integrator gives the parameters of NetKet's TDVP on the same samples."""
    hilbert = nk.hilbert.Spin(0.5, 9)
    graph = nk.graph.Grid([3, 3], pbc=False)
    operator = nk.operator.Ising(hilbert, graph, h=1.0).to_local_operator()
    model = PEPSOpenSketched(
        hilbert, 2, c=2, log_mode=True, param_dtype=dtype, kernel_init=normal(0.2)
    )
    options = dict(propagation_type=propagation)
    metric = nk.optimizer.qgt.QGTJacobianDense(
        diag_shift=1e-3, holomorphic=dtype is complex
    )
    solver = nk.optimizer.solver.cholesky
    found = []
    for shared, tol, preconditioner in (
        (True, None, "diagonal"),
        (True, 1e-9, "diagonal"),
        (True, 1e-9, "blocks"),
        (False, None, None),
    ):
        state = nk.vqs.MCState(
            nk.sampler.MetropolisLocal(hilbert, n_chains=16),
            model,
            n_samples=256,
            seed=0,
            sampler_seed=1,
        )
        heun = nkx.dynamics.Heun(dt=0.01)
        if shared:
            generator = NetworkOperator(operator)
            driver = TDVP_PEPS(
                generator,
                state,
                heun,
                diag_shift=1e-3,
                cg_tol=tol,
                preconditioner=preconditioner,
                **options,
            )
        else:
            options.update(qgt=metric, linear_solver=solver)
            driver = nkx.driver.TDVP(operator, state, heun, **options)
        start = jax.flatten_util.ravel_pytree(state.parameters)[0]
        driver.run(T=0.01, out=nk.logging.RuntimeLog(), show_progress=False)
        found.append(jax.flatten_util.ravel_pytree(state.parameters)[0] - start)
    direct, *iterative, expected = found
    np.testing.assert_allclose(direct, expected, rtol=1e-6, atol=1e-10)
    for update in iterative:
        np.testing.assert_allclose(update, expected, rtol=1e-5, atol=1e-8)


def test_unavailable_implementation():
    """A choice that does not apply is an error and not a silent fallback."""
    tensors = jnp.ones((2, 2, 2, 2, 2, 2, 2))
    for impl, message in (("triton", "do not cover"), ("cuda", "Unknown")):
        with pytest.raises(ValueError, match=message):
            Ket.build(tensors, 4, impl)


def _batch(kernel, arrays, outer, inner):
    """Map over the first two axes, but give an array without an axis that is None in ``outer`` or ``inner``."""
    arrays = [
        a if o == 0 else a[0] if i == 0 else a[0, 0]
        for a, o, i in zip(arrays, outer, inner)
    ]
    return jax.vmap(jax.vmap(kernel, inner), outer)(*arrays)


@pytest.mark.skipif(
    not triton.available(16, 8, jnp.float16),
    reason="needs a GPU and the extra `triton`",
)
@pytest.mark.parametrize("chi", [8, 16, 24])
def test_triton_kernels(chi):
    """Every Triton kernel gives the result of its ``einsum``, also under two batch axes.

    ``move_right``, ``move_left`` and ``sketch`` also run with site tensors, and ``sketch`` with random
    vectors, that lack the outer batch axis or both, as arrays shared by all samples do.
    """
    D = 8
    m, environment, site = (chi, chi, D), (chi, D, chi), (D, D, D, D)
    shapes = dict(
        move_right=(environment, m, (2, *site), m),
        move_left=(environment, m, (2, *site), m),
        close=((chi, chi, D), m, site, environment),
        project=((chi, chi, D), m, site, environment),
        sketch=(m, environment, (2, *site), (D, chi)),
        hole=(site, environment, m, environment, m),
        orthonormal=((D * chi, chi),),
    )
    keys = iter(jax.random.split(jax.random.key(0), 40))
    for name, inputs in shapes.items():
        arrays = [jax.random.normal(next(keys), (2, 3, *n)) / chi**0.5 for n in inputs]
        half = [a.astype("float16") for a in arrays]
        exact = [a.astype("float32") for a in half]
        n = len(inputs)
        batches = [((0,) * n, (0,) * n)]
        if name in ("move_right", "move_left", "sketch"):
            periodic = (2, 3) if name == "sketch" else (2,)
            shared = tuple(None if k in periodic else 0 for k in range(n))
            batches += [(shared, (0,) * n), (shared, shared)]
        for outer, inner in batches:
            got = _batch(getattr(triton, name), half, outer, inner)
            expected = _batch(getattr(einsum, name), exact, outer, inner)
            error = jnp.linalg.norm(got - expected) / jnp.linalg.norm(expected)
            assert error < 2e-3, (name, outer, inner, error)
