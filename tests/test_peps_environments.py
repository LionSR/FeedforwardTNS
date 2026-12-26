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

from netketx.driver import TDVP_PEPS, VMC_SR_PEPS, VMC_Renyi_PEPS, peps_renyi, peps_sr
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
    density,
    local_energy,
    local_energy_and_derivative,
    log_density_times_purification,
    patch_terms,
    purification,
)
from netketx.peps.boundary import log_amplitude
from netketx.peps.gauge import site_norms
from netketx.peps.kernels import einsum, layers_einsum, layers_triton, triton
from netketx.sampler import MetropolisPEPS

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
@pytest.mark.parametrize("fused", [2, 1])
def test_sketched_density_matrix_and_gradient(dtype, fused, monkeypatch):
    """Joined and separate layers of a PEPDO give the elements and derivatives of the exact one."""
    monkeypatch.setattr(density, "FUSED", fused)
    L, D, K = 4, 2, 3
    hilbert = nk.hilbert.Spin(0.5, L * L)
    options = dict(kernel_init=normal(0.5), param_dtype=dtype, log_mode=True)
    exact = PEPDOOpenExact(hilbert, D, K, **options)
    pairs = nk.hilbert.DoubledHilbert(hilbert).random_state(jax.random.key(1), SAMPLES)
    variables = exact.init(jax.random.key(0), pairs)
    sketched = PEPDOOpenSketched(hilbert, D, K, c=4, **options)
    _compare_derivatives(exact, sketched, variables, pairs, 1e-8)


@pytest.mark.parametrize("dtype", [jnp.float64, jnp.complex128])
def test_density_times_purification(dtype):
    """The network of three layers gives the product of the matrices."""
    L, D, d, K, n = 3, 2, 2, 2, 4
    tensors = normal(0.4)(jax.random.key(0), (L, L, d, D, D, D, D, K), dtype)
    # The bonds at the edges have one value.
    y, x, u, l, r, down = np.ogrid[:L, :L, :D, :D, :D, :D]
    outside = (y == 0) & (u > 0) | (y == L - 1) & (down > 0)
    outside = outside | (x == 0) & (l > 0) | (x == L - 1) & (r > 0)
    tensors = jnp.where(outside[:, :, None, ..., None], 0, tensors)

    spins, ancillas = (
        jnp.stack(jnp.unravel_index(jnp.arange(b ** (L * L)), (b,) * (L * L)), axis=-1)
        for b in (d, K)
    )
    rows, columns = jnp.ogrid[:L, :L]

    def amplitude(s, k):
        sites = tensors[rows, columns, s.reshape(L, L), ..., k.reshape(L, L)]
        return jnp.exp(log_amplitude(sites, 8, einsum))

    matrix = jax.lax.map(
        lambda s: jax.vmap(amplitude, (None, 0))(s, ancillas), spins, batch_size=64
    )
    exact = matrix @ matrix.conj().T @ matrix
    picked = jax.random.randint(jax.random.key(1), (2, n), 0, len(spins))
    states = (spins[picked[0]] * K + ancillas[picked[1]]).reshape(n, L, L)
    found = jnp.exp(log_density_times_purification(tensors, states, 32))
    np.testing.assert_allclose(found, exact[picked[0], picked[1]], rtol=1e-8)
    # The ten bits of a default product on a GPU are not enough where the terms cancel.
    single = tensors.astype(jnp.complex64 if dtype == jnp.complex128 else jnp.float32)
    rounded = jnp.exp(log_density_times_purification(single, states, 32))
    np.testing.assert_allclose(rounded, found, rtol=1e-3)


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
    weights = jnp.array([1, 2, 1, 1, 3, 1])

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


@pytest.mark.parametrize(("dtype", "power"), [(jnp.float64, 1), (jnp.complex128, 2)])
def test_renyi_free_energy(dtype, power):
    """The force of the driver is the exact gradient of the free energy, and its loss agrees with it."""
    beta = 1.5
    hilbert, operator, model = _purified_chain(dtype)
    states = jnp.asarray(hilbert.all_states())
    parameters = model.init(jax.random.key(0), states[:1])["params"]
    spins, ancillas = np.divmod(np.asarray(states, int), 2)
    places = spins @ [8, 4, 2, 1], ancillas @ [8, 4, 2, 1]
    dense = jnp.asarray(operator.to_dense())

    def free_energy(p):
        psi = jnp.exp(model.apply({"params": p}, states))
        psi = psi / jnp.linalg.norm(psi)
        matrix = jnp.zeros((16, 16), psi.dtype).at[places].set(psi)
        rho = matrix @ matrix.conj().T
        energy = (psi.conj() @ dense @ psi).real
        return beta * energy + jnp.log(jnp.sum(jnp.abs(rho) ** 2))

    exact, gradient = jax.value_and_grad(free_energy)(parameters)
    log_psi = model.apply({"params": parameters}, states)
    psi = jnp.exp(log_psi)
    weights = jnp.abs(psi) ** 2 / jnp.sum(jnp.abs(psi) ** 2)
    # The three layers are contracted in single precision, which sets the tolerance below.
    purities = peps_renyi.purity_estimators(
        model, parameters, states, ancilla=2, chi=16, trace_chi=16
    )
    values = beta * dense @ psi / psi + 2 * purities / (weights @ purities)

    def surrogate(p):
        change = model.apply({"params": p}, states)
        force = weights * (values - weights @ values)
        return 2 * jnp.sum(force * change.conj()).real

    jax.tree.map(
        lambda a, b: np.testing.assert_allclose(a, b, atol=1e-5),
        jax.grad(surrogate)(parameters),
        gradient,
    )

    state = nk.vqs.MCState(
        MetropolisPEPS(hilbert, exchange=False, n_chains=128, machine_pow=power),
        model,
        n_samples=1024,
        n_discard_per_chain=10,
        variables={"params": parameters},
        sampler_seed=1,
    )
    driver, direct = (
        VMC_Renyi_PEPS(
            NetworkOperator(operator),
            optax.sgd(0.05),
            beta=beta,
            ancilla=2,
            purity_chi=chi,
            purity_samples=count,
            diag_shift=1e-3,
            variational_state=state,
        )
        for chi, count in (((2, 16), 1024), (16, ()))
    )
    # The driver passes on the values whose force was compared above.
    samples = state.samples.reshape(-1, 4)
    energies = state.local_estimators(operator).data
    weights = peps_sr.sample_weights(state, samples)
    assert (weights is None) == (power == 2)
    if power != 2:
        size = jnp.abs(jnp.exp(model.apply({"params": parameters}, samples)))
        np.testing.assert_allclose(weights, size / size.mean(), rtol=1e-6)
    _, found, ((chosen, change, _),) = driver._local_loss(samples, energies, weights)
    found = found.reshape(-1).at[chosen].add(change).reshape(found.shape)
    truncated, purities = (
        peps_renyi.purity_estimators(
            model, parameters, samples, ancilla=2, chi=chi, trace_chi=16
        )
        for chi in (2, 16)
    )
    purity = jnp.average(purities, weights=weights).real
    expected = beta * energies + 2 * (purities / purity).reshape(energies.shape)
    # Corrected with all samples, the values are those of the larger bond dimension.
    np.testing.assert_allclose(found, expected, rtol=1e-5)
    error = jnp.log(purity / jnp.average(truncated, weights=weights).real)
    assert abs(error) > 1e-3
    np.testing.assert_allclose(
        driver._additional["EntropyError"], error, rtol=1e-3, atol=1e-5
    )

    # The two parts of the force are solved for one after the other.
    update, expected = (
        jax.flatten_util.ravel_pytree(d.compute_loss_and_update()[1])[0]
        for d in (driver, direct)
    )
    np.testing.assert_allclose(update, expected, atol=1e-3 * jnp.abs(expected).max())

    log = nk.logging.RuntimeLog()
    driver.run(12, out=log, show_progress=False)
    loss = log.data["FreeEnergy"]
    assert abs(loss["Mean"][0].real - exact) < 5 * loss["Sigma"][0]
    # Without the fixed norm every step makes the tensors larger.
    start, end = (
        site_norms(model.apply({"params": p}, method=model.site_tensors))
        for p in (parameters, state.parameters)
    )
    np.testing.assert_allclose(end, jnp.exp(jnp.log(start).mean()), rtol=1e-8)
    final = free_energy(state.parameters)
    assert final < exact - 0.1
    assert abs(loss["Mean"][-1].real - final) < 5 * loss["Sigma"][-1] + 0.05


def test_choice_of_samples():
    """Every sample is chosen as often as its chance says, and none twice."""
    sizes = jax.random.exponential(jax.random.key(0), (40,)) ** 3
    keys = jax.random.split(jax.random.key(1), 4000)
    choose = jax.vmap(partial(peps_renyi.choose_samples, count=10), (0, None))
    chosen, chances = choose(keys, sizes)
    assert np.all(np.diff(chosen, axis=1) > 0)
    totals = jnp.sum(sizes[chosen] / chances, axis=1)
    error = totals.std() / len(keys) ** 0.5
    assert abs(totals.mean() - sizes.sum()) < 5 * error
    # The chances follow the sizes, so the totals hardly fluctuate.
    assert totals.std() < 0.2 * totals.mean()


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
    not layers_triton.available(16, 4, jnp.float32, legs=2),
    reason="needs a GPU and the extra `triton`",
)
@pytest.mark.parametrize(
    ("D", "chi", "d", "K"),
    [
        (3, 24, 3, 2),
        (3, 32, 2, 2),
        (4, 64, 2, 2),
        (3, 96, 2, 2),
        (3, 48, 2, 4),
        (4, 64, 2, 4),
    ],
)
def test_triton_kernels_for_layers(D, chi, d, K):
    """Every kernel of a stack gives the result of its ``einsum``, for all three layers."""
    n = 3
    keys = iter(jax.random.split(jax.random.key(0), 40))

    def normals(*shape):
        return jax.random.normal(next(keys), shape, jnp.float32)

    site = normals(d, D, D, D, D, K)
    tables = [
        purification._tables(site, size) for size in (D, layers_triton.table_size(D))
    ]
    m, Q = normals(n, chi, D, chi), normals(n, chi, D, chi)
    vectors, before, after = (
        normals(D, chi),
        0.1 + jnp.arange(n) / 7,
        1 / (1 + jnp.arange(n)),
    )
    before, after = before.astype("float32"), after.astype("float32")
    for j, (table, padded) in enumerate(zip(*tables)):
        U, V = table.shape[3], table.shape[5]
        index = jnp.arange(n) % len(table)
        left, right = normals(n, D, D, chi, D, U, chi), normals(n, D, D, chi, D, V, chi)
        for name, arguments in dict(
            sketch=(m, right, None, index, vectors, after, purification._SKETCH[j]),
            project=(Q, left, None, index, m, before, purification._PROJECT[j]),
            close=(left, m, None, index, right, before, after),
        ).items():
            got, expected = (
                getattr(module, name)(*(t if a is None else a for a in arguments))
                for module, t in ((layers_triton, padded), (layers_einsum, table))
            )
            error = jnp.linalg.norm(got - expected) / jnp.linalg.norm(expected)
            assert error < 2e-3, (name, j, error)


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
        hole=(environment, m, environment, m),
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
