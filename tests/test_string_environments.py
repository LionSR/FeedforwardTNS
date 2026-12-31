"""String-bond states and MPS from cached partial products against full contractions."""

from dataclasses import replace

import flax.linen as nn
import jax
import jax.numpy as jnp
import netket as nk
import numpy as np
import optax
import pytest
from jax.nn.initializers import normal
from netket.operator import AbstractOperator

from netketx import experiment as x
from netketx.chains import local_energy_and_factors, pair_terms
from netketx.chains.kernels import einsum, triton
from netketx.chains.schedule import schedule
from netketx.driver.strings_sr import VMC_SR_Strings
from netketx.models import (
    DiagMPS,
    Lifted2DSBDO,
    Lifted2DSBS,
    Lines2DSBDO,
    Lines2DSBS,
    MPDOOpen,
    MPDOPeriodic,
    MPSOpen,
    MPSPeriodic,
    SnakeSBDO,
    SnakeSBS,
)
from netketx.models.utils import local_indices
from netketx.operator import NetworkOperator, PairOperator, network_terms
from netketx.sampler.strings import MetropolisStrings
from netketx.vqs import MCMixedState

L = 4
N = L * L
MODELS = {
    "lines": (Lines2DSBS, {}),
    "periodic lines": (Lines2DSBS, {"pbc": True}),
    "lifted lines": (Lifted2DSBS, {}),
    "snakes": (SnakeSBS, {"num_strings": 2}),
    "mps": (MPSOpen, {}),
    "periodic mps": (MPSPeriodic, {}),
}


def _model(name, hilbert, D=3, dtype=jnp.float64, spread=0.4):
    family, options = MODELS[name]
    return family(
        hilbert, bond_dim=D, kernel_init=normal(spread), param_dtype=dtype, log_mode=True,
        **options,
    )  # fmt: skip


def _j1_j2(hilbert, pbc):
    graph = nk.graph.Square(L, max_neighbor_order=2, pbc=pbc)
    return nk.operator.Heisenberg(hilbert, graph, J=[1.0, 0.5])


@pytest.mark.parametrize("dtype", [jnp.float64, jnp.complex128])
@pytest.mark.parametrize("name", MODELS)
def test_amplitudes_energies_and_derivatives(name, dtype):
    """They equal those of the model, evaluated for every connected configuration."""
    hilbert = nk.hilbert.Spin(0.5, N)
    model = _model(name, hilbert, dtype=dtype)
    x = hilbert.random_state(jax.random.key(0), 4)
    variables = model.init(jax.random.key(1), x)
    network = model.apply(variables, method=model.network)
    states, _ = local_indices(hilbert, x)
    logψ = model.apply(variables, x)
    ratio = jnp.exp(network.log_amplitude(states) - logψ)
    np.testing.assert_allclose(ratio, 1, rtol=1e-10)

    # Bonds across the boundary are pairs that are far apart on every kind of string.
    for operator in (
        nk.operator.Ising(hilbert, nk.graph.Square(L, pbc=False), h=2.0),
        _j1_j2(hilbert, pbc=True),
    ):
        connected, elements = operator.get_conn_padded(x)
        ratios = jnp.exp(model.apply(variables, connected) - logψ[:, None])
        expected = jnp.sum(elements * ratios, axis=-1)
        energies, factors = local_energy_and_factors(
            network, states, pair_terms(operator)
        )
        np.testing.assert_allclose(energies, expected, rtol=1e-9)

    # A change of the parameters changes ln(psi) by the contraction with the factors.
    direction = jax.tree.map(
        lambda a: jax.random.normal(jax.random.key(2), a.shape, a.dtype), variables
    )

    def tensors(v):
        return model.apply(v, method=model.network).tensors

    _, expected = jax.jvp(lambda v: model.apply(v, x), (variables,), (direction,))
    _, change = jax.jvp(tensors, (variables,), (direction,))
    left, right = factors
    labels = network.labels(states)
    p, c = np.indices(labels.shape[:2])[..., None]
    selected = change[c, p, labels]
    found = jnp.einsum("pcnra,pcnab,pcnrb->n", left, selected, right)
    np.testing.assert_allclose(found, expected, rtol=1e-9)


@pytest.mark.parametrize(
    ("name", "exchange", "power"),
    [("lines", True, 2), ("lines", False, 1), ("snakes", True, 2), ("mps", True, 2),
     ("periodic lines", True, 2)],
)  # fmt: skip
def test_sampler_leaves_the_distribution_invariant(name, exchange, power):
    """Chains that start with the exact distribution keep its correlations."""
    hilbert = nk.hilbert.Spin(0.5, N, total_sz=0 if exchange else None)
    model = _model(name, hilbert)
    everything = np.asarray(hilbert.all_states())
    variables = model.init(jax.random.key(3), everything[:1])
    logψ = jax.lax.map(
        lambda x: model.apply(variables, x[None])[0].real,
        jnp.asarray(everything),
        batch_size=4096,
    )
    p = np.asarray(jax.nn.softmax(power * logψ))
    chains = 4096
    sampler = MetropolisStrings(
        hilbert,
        graph=nk.graph.Square(L, pbc=False) if exchange else None,
        n_chains=chains,
        machine_pow=power,
        sweep_size=5,
    )
    state = nk.vqs.MCState(
        sampler, model, variables=variables, n_samples=chains, n_discard_per_chain=0
    )
    start = np.random.default_rng(0).choice(len(p), chains, p=p / p.sum())
    σ = jnp.asarray(everything[start], state.sampler_state.σ.dtype)
    state.sampler_state = state.sampler_state.replace(σ=σ)
    samples = np.asarray(state.samples).reshape(chains, -1)

    def pairs(x):
        i, j = np.triu_indices(N, 1)
        return np.concatenate([x, x[:, i] * x[:, j]], axis=1).astype(float)

    exact = p @ pairs(everything)
    error = np.sqrt((p @ pairs(everything) ** 2 - exact**2) / chains)
    deviation = (pairs(samples).mean(axis=0) - exact) / error
    assert np.abs(deviation).max() < 5
    assert np.sqrt(np.mean(deviation**2)) < 1.5
    assert 0.03 < state.sampler_state.acceptance < 1
    # Not only the start is right: the chains have moved.
    assert np.mean(np.any(samples != everything[start], axis=1)) > 0.5
    log_prob = power * model.apply(variables, samples).real
    np.testing.assert_allclose(state.sampler_state.log_prob, log_prob, atol=1e-6)


@pytest.mark.parametrize("graph", [True, False])
def test_chains_do_not_cycle_at_infinite_temperature(graph):
    """Every move is as good as its inverse there, and the moves have a fixed order."""
    problem, ansatz = x.Heisenberg(L=8), x.MPDO(bond_dim=1)
    hi = nk.hilbert.Spin(0.5, 8, total_sz=0 if graph else None)
    model = ansatz.module(problem, hi, log=True)
    pairs = nk.hilbert.DoubledHilbert(hi).random_state(jax.random.key(0), 1)
    params = model.init(jax.random.key(1), pairs)["params"]
    variables = {"params": ansatz.identity(params, problem)}

    def diagonal(variables, s):
        return model.apply(variables, jnp.concatenate((s, s), axis=-1))

    sampler = MetropolisStrings(
        hi,
        graph=nk.graph.Chain(8) if graph else None,
        diagonal_of=model,
        machine_pow=1,
        n_chains=512,
    )
    state = sampler.init_state(diagonal, variables, seed=2)
    samples, _ = sampler.sample(diagonal, variables, state=state, chain_length=9)
    overlaps = (samples[:, :1] * samples[:, 1:]).mean(axis=(0, 2))
    assert np.abs(overlaps).max() < 0.2


@pytest.mark.parametrize("name", ["lines", "periodic lines"])
@pytest.mark.parametrize(
    ("dtype", "options"),
    [(jnp.float64, {"momentum": 0.8, "proj_reg": 1.0}), (jnp.complex128, {})],
)
def test_factorized_jacobian_gives_the_update_of_netket(name, dtype, options):
    """Two steps, so that the momentum enters."""
    hilbert = nk.hilbert.Spin(0.5, N, total_sz=0)
    graph = nk.graph.Square(L, pbc=False)
    operator = _j1_j2(hilbert, pbc=False) + 0.5
    model = _model(name, hilbert, D=2, dtype=dtype, spread=0.3)
    results = []
    for driver in (nk.driver.VMC_SR, VMC_SR_Strings):
        sampler = nk.sampler.MetropolisExchange(hilbert, graph=graph, n_chains=16)
        state = nk.vqs.MCState(sampler, model, n_samples=32, seed=0, sampler_seed=1)
        vmc = driver(
            operator if driver is nk.driver.VMC_SR else NetworkOperator(operator),
            optax.sgd(0.02),
            diag_shift=0.01,
            variational_state=state,
            **options,
        )
        vmc.run(2, out=None, show_progress=False)
        average = vmc._loss_stats_online
        results.append((state.parameters, average.mean, average.variance))
    jax.tree.map(
        lambda a, b: np.testing.assert_allclose(a, b, rtol=1e-7, atol=1e-9), *results
    )


def test_precision_of_the_metric_is_refused():
    """The driver would ignore it without a word."""
    hilbert = nk.hilbert.Spin(0.5, N, total_sz=0)
    with pytest.raises(ValueError, match="sr_dtype"):
        VMC_SR_Strings(
            _j1_j2(hilbert, pbc=False),
            optax.sgd(0.02),
            diag_shift=0.01,
            variational_state=nk.vqs.MCState(
                nk.sampler.MetropolisLocal(hilbert, n_chains=16),
                _model("lines", hilbert),
                n_samples=16,
            ),
            sr_dtype=jnp.float64,
        )


@pytest.mark.parametrize("dtype", [jnp.float64, jnp.complex128])
@pytest.mark.parametrize("family", [MPSOpen, MPSPeriodic, DiagMPS, MPDOOpen])
def test_chain_derivatives(family, dtype):
    """First and second derivatives of a chain agree with finite differences."""
    hilbert = nk.hilbert.Spin(0.5, 10)
    mixed = family is MPDOOpen
    space = nk.hilbert.DoubledHilbert(hilbert) if mixed else hilbert
    model = family(
        hilbert, bond_dim=3, kernel_init=normal(0.3), param_dtype=dtype, log_mode=True
    )
    x = space.random_state(jax.random.key(0), 3)
    variables = model.init(jax.random.key(1), x)
    keys = iter(jax.random.split(jax.random.key(2), 10))
    direction = jax.tree.map(
        lambda a: jax.random.normal(next(keys), a.shape, a.dtype), variables
    )

    def along(t):
        moved = jax.tree.map(lambda a, b: a + t * b, variables, direction)
        return jnp.sum(model.apply(moved, x).real)

    def slope(t):
        return (along(t + h) - along(t - h)) / (2 * h)

    h = 1e-4
    first = jax.grad(along)
    np.testing.assert_allclose(first(0.0), slope(0.0), rtol=1e-5)
    np.testing.assert_allclose(jax.jvp(along, (0.0,), (1.0,))[1], first(0.0), rtol=1e-9)
    second = (first(h) - first(-h)) / (2 * h)
    np.testing.assert_allclose(jax.grad(first)(0.0), second, rtol=1e-5)


@pytest.mark.parametrize("graph", [True, False])
@pytest.mark.parametrize(
    ("family", "options"),
    [(Lines2DSBDO, {}), (SnakeSBDO, {}), (MPDOOpen, {}), (Lifted2DSBDO, {"pbc": True})],
)
def test_density_matrix_sampler(family, options, graph):
    """The chains of transfer matrices give the elements, and the sampler keeps their squares."""
    hilbert = nk.hilbert.Spin(0.5, 4)
    model = family(
        hilbert, bond_dim=2, kernel_init=normal(0.4), log_mode=True, **options
    )
    space = nk.hilbert.DoubledHilbert(hilbert)
    everything = space.all_states()
    variables = model.init(jax.random.key(1), everything[:1])
    logρ = model.apply(variables, everything)
    network = model.apply(variables, method=model.network)
    labels = hilbert.states_to_local_indices(everything.reshape(-1, 4))
    rows, columns = jnp.split(labels.reshape(-1, 8), 2, axis=-1)
    ratio = jnp.exp(network.log_amplitude(2 * rows + columns) - logρ)
    np.testing.assert_allclose(ratio, 1, rtol=1e-10)

    # An exchange conserves the magnetization of both labels: start and end with total zero.
    kept = np.arange(len(everything))
    if graph:
        halves = np.asarray(everything).reshape(-1, 2, 4).sum(axis=-1)
        kept = np.flatnonzero(np.all(halves == 0, axis=1))
    p = np.asarray(jax.nn.softmax(2 * logρ.real[kept]))
    chains = 4096
    sampler = MetropolisStrings(
        space,
        graph=nk.graph.Square(2, pbc=False) if graph else None,
        n_chains=chains,
        sweep_size=3,
    )
    state = sampler.init_state(model, variables, seed=0)
    start = kept[np.random.default_rng(0).choice(len(p), chains, p=p / p.sum())]
    state = state.replace(σ=jnp.asarray(everything[start], state.σ.dtype))
    samples, state = sampler.sample(model, variables, state=state, chain_length=1)
    numbers = np.asarray(space.states_to_numbers(samples.reshape(chains, -1)))
    numbered = np.asarray(space.states_to_numbers(everything[kept]))
    counts = np.bincount(numbers, minlength=space.n_states)
    assert counts[numbered].sum() == chains
    expected = chains * p
    common = expected > 5
    χ2 = np.sum((counts[numbered] - expected)[common] ** 2 / expected[common])
    assert χ2 < common.sum() + 5 * np.sqrt(2 * common.sum())
    assert (
        np.mean(numbers != np.asarray(space.states_to_numbers(everything[start]))) > 0.3
    )


def test_many_local_states():
    """The labels of a pair of sites do not fit in the eight bits of the samples."""
    hilbert = nk.hilbert.Fock(n_max=11, N=4)
    a, n = nk.operator.boson.destroy, nk.operator.boson.number
    operator = sum(
        a(hilbert, i) @ a(hilbert, i + 1).H + a(hilbert, i + 1) @ a(hilbert, i).H
        + n(hilbert, i) @ n(hilbert, i + 1)
        for i in range(3)
    ).to_jax_operator()  # fmt: skip
    model = _model("mps", hilbert, D=2)
    x = hilbert.random_state(jax.random.key(0), 20, dtype=jnp.int8)
    variables = model.init(jax.random.key(1), x)
    network = model.apply(variables, method=model.network)
    connected, elements = operator.get_conn_padded(x)
    ratios = jnp.exp(
        model.apply(variables, connected) - model.apply(variables, x)[:, None]
    )
    states, _ = local_indices(hilbert, x)
    energies = local_energy_and_factors(network, states, pair_terms(operator))[0]
    np.testing.assert_allclose(energies, jnp.sum(elements * ratios, axis=-1), rtol=1e-9)


@pytest.mark.parametrize("graph", [True, False])
@pytest.mark.parametrize(
    ("family", "options"),
    [
        (Lines2DSBDO, {}),
        (SnakeSBDO, {"param_dtype": complex}),
        (MPDOOpen, {}),
        (MPDOPeriodic, {}),
    ],
)
def test_sampler_of_the_diagonal(family, options, graph):
    """The default ``sampler_diag`` of a mixed state keeps the diagonal of the density matrix."""
    hilbert = nk.hilbert.Spin(0.5, 4)
    model = family(
        hilbert, bond_dim=2, kernel_init=normal(0.4), log_mode=True, **options
    )
    chains = 4096
    sampler = MetropolisStrings(
        nk.hilbert.DoubledHilbert(hilbert),
        graph=nk.graph.Square(2, pbc=False) if graph else None,
        n_chains=chains,
        sweep_size=3,
    )
    state = MCMixedState(
        sampler, model, n_samples=chains, n_samples_diag=chains,
        n_discard_per_chain_diag=0, seed=1, sampler_seed=2,
    )  # fmt: skip
    diagonal = state.diagonal
    everything = np.asarray(hilbert.all_states())
    # An exchange conserves the magnetization: start and end with total zero.
    kept = np.flatnonzero((everything.sum(axis=1) == 0) | (not graph))
    weights = np.diag(state.to_matrix()).real[kept]
    p = weights / weights.sum()
    start = kept[np.random.default_rng(0).choice(len(p), chains, p=p)]
    σ = jnp.asarray(everything[start], diagonal.sampler_state.σ.dtype)
    diagonal.sampler_state = diagonal.sampler_state.replace(σ=σ)
    samples = diagonal.samples.reshape(chains, -1)
    numbers = np.asarray(hilbert.states_to_numbers(samples))
    counts = np.bincount(numbers, minlength=hilbert.n_states)[kept]
    assert counts.sum() == chains
    χ2 = np.sum((counts - chains * p) ** 2 / (chains * p))
    assert χ2 < len(p) + 5 * np.sqrt(2 * len(p))
    assert np.mean(numbers != start) > 0.2
    np.testing.assert_allclose(
        diagonal.sampler_state.log_prob, diagonal.log_value(samples).real, atol=1e-6
    )


class _Doubled(nn.Module):
    """A model of a user: the square of an MPS, whose operators the test registers."""

    mps: MPSOpen

    @property
    def hilbert(self):
        return self.mps.hilbert

    def __call__(self, x):
        return 2 * self.mps(x)

    def network(self, dtype=None, impl="auto"):
        one = self.mps.network(dtype, impl)
        tensors = jnp.concatenate([one.tensors, one.tensors])
        return replace(one, tensors=tensors, paths=2 * one.paths)


@network_terms.dispatch
def _(model: _Doubled, operator: AbstractOperator):
    return pair_terms(operator)


@pytest.mark.parametrize(
    ("name", "chunk_size"),
    [*((name, 2) for name in MODELS), ("lines", None), ("own", None)],
)
def test_network_operator(name, chunk_size):
    """It gives the estimators of the operator it wraps, for the models it knows and new ones."""
    hilbert = nk.hilbert.Spin(0.5, N)
    model = _Doubled(_model("mps", hilbert)) if name == "own" else _model(name, hilbert)
    sampler = nk.sampler.MetropolisLocal(hilbert, n_chains=4)
    state = nk.vqs.MCState(
        sampler, model, n_samples=8, seed=0, sampler_seed=1, chunk_size=chunk_size
    )
    operator = _j1_j2(hilbert, pbc=True) + 0.7
    wrapped = NetworkOperator(operator)
    found, expected = (state.local_estimators(o).data for o in (wrapped, operator))
    np.testing.assert_allclose(found, expected, rtol=1e-9)
    np.testing.assert_allclose(
        state.expect(wrapped).mean, state.expect(operator).mean, rtol=1e-9
    )
    jax.tree.map(
        lambda a, b: np.testing.assert_allclose(a, b, rtol=1e-7, atol=1e-10),
        *(state.expect_and_grad(o)[1] for o in (wrapped, operator)),
    )
    assert wrapped.terms(model) is wrapped.terms(model)


def test_network_operator_refuses():
    """What has no fast evaluation is an error and not a silent fallback."""
    hilbert = nk.hilbert.Spin(0.5, N)
    z = nk.operator.spin.sigmaz
    flip = nk.operator.spin.sigmax(hilbert, 0)
    with pytest.raises(NotImplementedError, match=r"DiagMPS has no network"):
        NetworkOperator(flip).terms(DiagMPS(hilbert, bond_dim=2))
    triple = z(hilbert, 0) @ z(hilbert, 1) @ z(hilbert, 2)
    with pytest.raises(NotImplementedError, match="3 sites"):
        NetworkOperator(triple).terms(_model("lines", hilbert))
    with pytest.raises(NotImplementedError, match="3 sites"):
        PairOperator(triple)


def test_density_matrix_energy_is_refused():
    hilbert = nk.hilbert.Spin(0.5, 2)
    space = nk.hilbert.DoubledHilbert(hilbert)
    model = MPDOOpen(hilbert, bond_dim=2, log_mode=True)
    state = nk.vqs.MCState(nk.sampler.MetropolisLocal(space), model, n_samples=16)
    operator = PairOperator(nk.operator.spin.sigmaz(space, 0))
    with pytest.raises(NotImplementedError, match="density matrices"):
        state.expect(operator)


def test_unavailable_implementation():
    """A choice that does not apply is an error and not a silent fallback."""
    hilbert = nk.hilbert.Spin(0.5, N)
    model = _model("periodic mps", hilbert)
    variables = model.init(jax.random.key(0), hilbert.all_states()[:1])
    for impl, message in (("triton", "do not cover"), ("cuda", "Unknown")):
        with pytest.raises(ValueError, match=message):
            model.apply(variables, None, impl, method=model.network)


def test_real_matrices():
    """The products of the real matrices are those of the complex ones, as the fused sweep needs them."""
    keys = jax.random.split(jax.random.key(0), 4)
    left, right = (jax.random.normal(key, 3, complex) for key in keys[:2])
    a, b = (jax.random.normal(key, (3, 3), complex) for key in keys[2:])
    row = jnp.concatenate([left.real, left.imag])
    column = jnp.concatenate([right.real, -right.imag])
    found = row @ triton._real_matrices(a) @ triton._real_matrices(b) @ column
    np.testing.assert_allclose(found, (left @ a @ b @ right).real, rtol=1e-12)


@pytest.mark.skipif(
    not triton.available(8, jnp.dtype("float64"), False),
    reason="needs a GPU and the extra `triton`",
)
@pytest.mark.parametrize("name", ["lines", "snakes"])
@pytest.mark.parametrize(
    ("dtype", "D"),
    [(dtype, D) for dtype in (jnp.float32, jnp.float64) for D in (3, 16, 32, 64)]
    + [(dtype, D) for dtype in (jnp.complex64, jnp.complex128) for D in (3, 16, 32)],
)
def test_triton_kernels(name, D, dtype):
    """With the same random numbers the kernels move every sample as ``einsum`` does."""
    hilbert = nk.hilbert.Spin(0.5, N)
    model = _model(name, hilbert, D=D, dtype=dtype, spread=0.5 / D**0.5)
    x = hilbert.random_state(jax.random.key(0), 100)
    variables = model.init(jax.random.key(1), x)
    network = model.apply(variables, method=model.network)
    states, _ = local_indices(hilbert, x)
    edges = tuple(map(tuple, np.sort(nk.graph.Square(L, pbc=False).edges()).tolist()))
    for moves, shift in ((edges, 0), (tuple((i, i) for i in range(N)), 1)):
        plan = schedule(network.paths, moves, 2)
        uniforms = jax.random.uniform(jax.random.key(2), (len(plan.moves), 100))
        proposals = jnp.full(uniforms.shape, shift)
        expected, found = (
            kernel.sweep(network, plan, states, uniforms, proposals, (2, 1))
            for kernel in (einsum, triton)
        )
        jax.tree.map(np.testing.assert_array_equal, found, expected)
        assert np.any(expected[0] != states)

    keys = jax.random.split(jax.random.key(3))
    left, right = (jax.random.normal(key, (5, 100, D), dtype) for key in keys)
    labels = jax.random.randint(jax.random.key(4), (5, 100), 0, 2)
    expected, found = (
        kernel.overlaps(left, right, labels) for kernel in (einsum, triton)
    )
    assert found.dtype == expected.dtype
    tolerance = 1e-6 if dtype in (jnp.float32, jnp.complex64) else 1e-12
    np.testing.assert_allclose(
        found, expected, atol=tolerance * float(jnp.max(jnp.abs(expected)))
    )
