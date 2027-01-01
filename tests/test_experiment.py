"""Declarative experiments: configurations, runs on disk, training and evaluation."""

from importlib import import_module
from typing import get_args

import jax
import jax.numpy as jnp
import msgspec
import netket as nk
import numpy as np
import pytest

from netketx import experiment as x
from netketx.experiment import __main__ as cli
from netketx.experiment import replace, vmc
from netketx.experiment.__main__ import main
from netketx.experiment.config import dump
from netketx.experiment.store import OrbaxCheckpointer
from netketx.operator import NetworkOperator
from netketx.vqs import annealed_entropy

SMALL = x.Sampling(chains=4, samples=32, diagonal_samples=32)
CHAIN = x.Ising(L=4)
SQUARE = x.Ising(L=4, dim=2)


def small(cls) -> x.Ansatz:
    """The family at its cheapest size."""
    sizes = {"bond_dim": 2, "width": 2, "features": 1, "alpha": 1.0}
    return cls(**{name: sizes[name] for name in cls.__struct_fields__ if name in sizes})


def experiment(ansatz=None, **changes) -> x.Experiment:
    ansatz = ansatz or x.MPS(bond_dim=2)
    objective = x.Renyi(beta=0.4) if ansatz.mixed else x.GroundState()
    defaults = dict(
        problem=CHAIN, ansatz=ansatz, objective=objective, sampling=SMALL, steps=1
    )
    return x.Experiment(**defaults | changes)


@pytest.mark.parametrize("family", x.FAMILIES, ids=lambda cls: cls.__name__)
def test_every_family_trains(family, tmp_path):
    e = experiment(small(family), problem=SQUARE, optimizer=x.Adam(lr=1e-3))
    run = x.train(e, root=tmp_path)
    assert run.step == 1
    params = run.variables()["params"]
    assert all(np.isfinite(p).all() for p in jax.tree.leaves(params))


@pytest.mark.parametrize(
    "e",
    [
        experiment(),
        experiment(x.MPDO(bond_dim=3, kraus_dim=1), start=x.Identity()),
        experiment(
            x.EPDOxNDM(ndm=x.NDM(ancilla=2.0)),
            objective=x.TargetEnergy(lamda=0.5, energy_density=-1.0),
            optimizer=x.SR(decay=100),
            start=x.FromRun(run="abc"),
            amplitudes="raw",
        ),
    ],
)
def test_encoding_round_trips(e):
    assert msgspec.json.decode(msgspec.json.encode(e), type=x.Experiment) == e


def test_files_tag_only_choices(tmp_path):
    path = tmp_path / "e.toml"
    path.write_text(
        'steps = 7\n[problem]\ntype = "Heisenberg"\nL = 6\n'
        '[ansatz]\ntype = "MPDO"\n[objective]\ntype = "Renyi"\nbeta = 1.5\n'
        "[sampling]\nchains = 8\n"
    )
    e = x.load(path, x.Experiment)
    assert e == x.Experiment(
        problem=x.Heisenberg(L=6),
        ansatz=x.MPDO(),
        objective=x.Renyi(beta=1.5),
        sampling=x.Sampling(chains=8),
        steps=7,
    )


@pytest.mark.parametrize(
    ("changes", "message"),
    [
        (dict(ansatz=x.MPDO()), "GroundState does not apply to a density operator"),
        (dict(objective=x.Renyi(beta=1.0)), "Renyi does not apply to a pure state"),
        (dict(start=x.Identity()), "Identity starts a density operator"),
    ],
)
def test_inconsistent_experiments(changes, message):
    with pytest.raises(ValueError, match=message):
        replace(experiment(), **changes)


def test_steps_continue_and_anything_else_forks(tmp_path):
    e = experiment(steps=2)
    first = x.train(e, root=tmp_path)
    assert x.Run.of(replace(e, steps=50), tmp_path) == first
    assert x.Run.of(replace(e, seed=1), tmp_path) != first
    assert first.path.name.startswith("MPS-Ising-GroundState-")

    again = x.train(replace(e, steps=4), root=tmp_path)
    assert again == first
    assert again.step == 4
    assert again.history["Energy"]["iters"] == [0, 1, 2, 3]
    assert again.experiment.steps == 4
    assert x.Run.find(first.id, tmp_path) == first
    assert [run.id for run in x.runs(tmp_path)] == [first.id]


def test_arrays_without_entries_are_stored(tmp_path):
    """Models on the smallest lattices have such parameters, and Orbax refuses them."""
    state = {"a": jnp.ones(2), "b": {"c": jnp.zeros((0, 3), jnp.complex64)}}
    with OrbaxCheckpointer(tmp_path) as checkpointer:
        checkpointer.save(1, state)
        checkpointer.wait()
        for target in (None, state):
            stored = checkpointer.read(target=target).state
            jax.tree.map(np.testing.assert_array_equal, stored, state)
            assert stored["b"]["c"].dtype == jnp.complex64


@pytest.mark.parametrize("family", x.FAMILIES, ids=lambda cls: cls.__name__)
def test_families_on_a_chain(family):
    """Every family has a model of a chain or says that it needs a square lattice."""
    chain = x.Ising(L=5)  # not a square number, so no family can take it for a square
    hi = chain.hilbert()
    if family.square:
        with pytest.raises(ValueError, match="needs a square lattice"):
            small(family).module(chain, hi)
        return
    states = jnp.tile(hi.all_states(), 2 if family.mixed else 1)
    jax.eval_shape(small(family).module(chain, hi).init, jax.random.key(0), states)


def test_record_refuses_another_experiment(tmp_path):
    run = x.Run.of(experiment(), tmp_path)
    with pytest.raises(ValueError, match="is not the experiment"):
        run.record(experiment(seed=3))


def test_warm_start_copies_the_source(tmp_path):
    source = x.train(experiment(x.MPDO(bond_dim=2)), root=tmp_path)
    warm = experiment(
        x.MPDO(bond_dim=2),
        objective=x.Renyi(beta=0.5),
        start=x.FromRun(run=source.id),
        steps=0,
    )
    ham, hi, lattice = warm.problem.build()
    state = vmc.variational_state(warm, hi, lattice, ham)
    vmc.start(warm, state, tmp_path)
    expected = source.variables()["params"]
    for a, b in zip(
        jax.tree.leaves(state.parameters), jax.tree.leaves(expected), strict=True
    ):
        np.testing.assert_array_equal(a, b)


@pytest.mark.parametrize(
    ("problem", "family", "options"),
    [
        (CHAIN, x.MPS, {}),
        (
            SQUARE,
            x.BackflowSBS,
            dict(patterns=("lines", "snakes"), encoder="graph", features=2),
        ),
    ],
)
def test_growth_keeps_the_amplitudes(problem, family, options, tmp_path):
    small = experiment(family(bond_dim=2, **options), problem=problem)
    source = x.train(small, root=tmp_path)
    grown = replace(
        small,
        ansatz=family(bond_dim=3, **options),
        start=x.FromRun(run=source.id),
        steps=0,
    )
    ham, hi, lattice = problem.build()

    def started(scale=1):
        """The grown state, from its initial parameters multiplied by ``scale``."""
        state = vmc.variational_state(grown, hi, lattice, ham)
        state.parameters = jax.tree.map(lambda p: scale * p, state.parameters)
        vmc.start(grown, state, tmp_path)
        return state

    s = hi.random_state(jax.random.key(0), 32)
    np.testing.assert_allclose(
        started(scale=0).log_value(s),
        small.ansatz.module(problem, hi).apply(source.variables(), s),
        atol=1e-10,
    )
    # The new entries come from the initial parameters, so the seed fixes them.
    assert_same = np.testing.assert_array_equal
    jax.tree.map(assert_same, started().parameters, started().parameters)


@pytest.mark.parametrize("dtype", ["float64", "complex128"])
def test_doubled_metric_trains_density_operators(dtype, tmp_path):
    ansatz = x.BackflowSBDO(bond_dim=2, encoder="graph", features=1, dtype=dtype)
    e = experiment(ansatz, problem=SQUARE, optimizer=x.DoubledSR(), steps=2)
    params = x.train(e, root=tmp_path).variables()["params"]
    assert all(np.isfinite(p).all() for p in jax.tree.leaves(params))


@pytest.mark.parametrize("amplitudes", ["log", "raw"])
def test_doubled_metric_uses_the_gradient_chunks(amplitudes, monkeypatch):
    e = experiment(x.MPDO(bond_dim=2), optimizer=x.DoubledSR(), amplitudes=amplitudes)
    ham, hi, lattice = e.problem.build()
    state = vmc.variational_state(e, hi, lattice, ham, x.Resources(chunk_size=16))
    sr = e.optimizer.preconditioner(log=amplitudes == "log", mixed=True)
    chunks = []
    jacobian = nk.jax.jacobian

    def spy(*args, chunk_size=None, **kwargs):
        chunks.append(chunk_size)
        return jacobian(*args, chunk_size=chunk_size, **kwargs)

    monkeypatch.setattr(nk.jax, "jacobian", spy)
    grad = jax.tree.map(jnp.ones_like, state.parameters)
    reference = sr(state, grad)
    state.chunk_size_grad = 8
    chunked = sr(state, grad)
    assert chunks == [16, 8]
    jax.tree.map(
        lambda a, b: np.testing.assert_allclose(a, b, rtol=1e-6, atol=1e-9),
        chunked,
        reference,
    )


def test_doubled_metric_needs_a_density_operator():
    with pytest.raises(ValueError, match="density operator"):
        experiment(optimizer=x.DoubledSR())


def test_evaluated_entropy_is_consistent(tmp_path):
    """The annealed entropy and the direct purity agree on 4 sites."""
    sampling = replace(SMALL, rule="replica")
    e = experiment(x.MPDO(bond_dim=2), sampling=sampling, start=x.Identity())
    values = x.evaluate(
        x.train(e, root=tmp_path), samples=4096, diagonal_samples=16384
    )["values"]
    entropy, purity = values["Entropy"], values["Purity"]
    error = np.hypot(entropy["Sigma"], purity["Sigma"] / purity["Mean"])
    assert abs(entropy["Mean"] + np.log(purity["Mean"])) < 5 * error + 1e-12


def test_backflow_refuses_mixed_boundaries():
    ansatz = x.BackflowSBS(patterns=("lines", "loops"))
    with pytest.raises(ValueError, match="open and closed"):
        ansatz.module(SQUARE, SQUARE.hilbert())


@pytest.mark.parametrize("amplitudes", ["log", "raw"])
@pytest.mark.parametrize("ansatz", [x.MPS(bond_dim=2), x.MPDO(bond_dim=2)])
def test_auto_chunk(ansatz, amplitudes, tmp_path, capsys):
    resources = x.Resources(auto_chunk=True, chunk_size=64)
    e = experiment(ansatz, optimizer=x.SR(), amplitudes=amplitudes)
    assert x.train(e, root=tmp_path, resources=resources).step == 1
    assert "Chunk size tuning complete" in capsys.readouterr().out


def test_identity_start_is_nearly_maximally_mixed(tmp_path):
    e = experiment(x.MPDO(bond_dim=2), start=x.Identity(), steps=0)
    ham, hi, lattice = e.problem.build()
    state = vmc.variational_state(e, hi, lattice, ham)
    vmc.start(e, state, tmp_path)
    s = hi.all_states()
    diagonal = state.log_value(jnp.hstack([s, s])).real
    assert np.ptp(diagonal) < 0.1


def test_evaluation_and_table(tmp_path):
    run = x.train(experiment(x.MPDO(bond_dim=2)), root=tmp_path)
    result = x.evaluate(run, samples=64, diagonal_samples=64)
    assert result["step"] == 1
    values = result["values"]
    assert {"Energy", "Entropy", "Purity", "FreeEnergy", "mz_squared"} <= set(values)
    np.testing.assert_allclose(
        values["FreeEnergy"]["Mean"],
        0.4 * values["Energy"]["Mean"] - values["Entropy"]["Mean"],
    )
    [row] = x.table(x.runs(tmp_path)).to_dict("records")
    assert row["ansatz.type"] == "MPDO"
    assert row["objective.beta"] == 0.4
    assert row["FreeEnergy"] == values["FreeEnergy"]["Mean"]


@pytest.mark.parametrize("amplitudes", ["log", "raw"])
@pytest.mark.parametrize(
    "optimizer", [x.Adam(), x.SGD(decay=10), x.SR(), x.SR(minsr=True)], ids=repr
)
@pytest.mark.parametrize("mixed", [False, True])
def test_drivers_resume(optimizer, amplitudes, mixed, tmp_path):
    ansatz = x.MPDO(bond_dim=2) if mixed else x.MPS(bond_dim=2)
    e = experiment(ansatz, optimizer=optimizer, amplitudes=amplitudes)
    if getattr(optimizer, "minsr", False) and (mixed or amplitudes == "raw"):
        with pytest.raises(ValueError, match="MinSR"):
            x.train(e, root=tmp_path)
        return
    x.train(e, root=tmp_path)
    assert x.train(replace(e, steps=2), root=tmp_path).step == 2


def test_failed_solve_keeps_the_checkpoint(tmp_path, monkeypatch):
    e = experiment(x.MPDO(bond_dim=2), optimizer=x.SR())
    run = x.train(e, root=tmp_path)
    before = run.variables()

    def failed(qgt, force, *, x0=None):
        return jnp.full_like(force, jnp.nan), {"solver_failed": jnp.array(True)}

    # The package hides its submodules, so a dotted path may not resolve.
    module = import_module("netketx.driver.renyi_sr")
    monkeypatch.setattr(module, "_solve", failed)
    with pytest.raises(FloatingPointError, match="SR solve failed at step 1"):
        x.train(replace(e, steps=3), root=tmp_path)
    assert run.step == 1
    jax.tree.map(np.testing.assert_array_equal, run.variables(), before)


@pytest.mark.parametrize("optimizer", [x.SR(lr=1e200), x.SGD(lr=1e200)])
@pytest.mark.parametrize("mixed", [False, True])
def test_divergence_keeps_finite_parameters(optimizer, mixed, tmp_path):
    ansatz = x.MPDO(bond_dim=2) if mixed else x.MPS(bond_dim=2)
    e = experiment(ansatz, optimizer=optimizer, steps=4)
    with pytest.raises(FloatingPointError):
        x.train(e, root=tmp_path, resources=x.Resources(checkpoint_every=1))
    run = x.Run.of(e, tmp_path)
    assert run.step == 1
    for leaf in jax.tree.leaves(run.variables()):
        assert np.isfinite(leaf).all()


@pytest.mark.parametrize(
    "e",
    [
        experiment(),
        experiment(x.MPDO(bond_dim=2)),
        experiment(
            x.MPDO(bond_dim=2),
            objective=x.ImaginaryTime(),
            optimizer=x.SR(),
            start=x.Identity(),
        ),
    ],
    ids=lambda e: type(e.objective).__name__,
)
def test_low_acceptance_stops_a_run(e, tmp_path, monkeypatch):
    monkeypatch.setattr("netketx.callbacks.acceptance.THRESHOLD", 1.1)
    run = x.train(replace(e, steps=20), root=tmp_path)
    assert run.step == 7
    assert ("acceptance_diag" in run.history) == e.ansatz.mixed


@pytest.mark.parametrize("rule", get_args(x.Sampling.__annotations__["rule"]))
def test_sampling_rules(rule):
    ham, hi, lattice = CHAIN.build()
    sampling = replace(SMALL, rule=rule)
    pure, mixed = (a.module(CHAIN, hi) for a in (x.MPS(), x.MPDO()))
    density_only = {"replica", "custom-local", "local-exchange"}
    if rule in density_only:
        with pytest.raises(ValueError, match="density operators only"):
            sampling.pure(hi, lattice, ham, log=True, model=pure)
    else:
        assert sampling.pure(hi, lattice, ham, log=True, model=pure).hilbert == hi
    q, p = sampling.mixed(hi, lattice, ham, log=True, model=mixed)
    assert (q.hilbert.size, p.hilbert.size) == (2 * hi.size, hi.size)


@pytest.mark.parametrize(
    ("ansatz", "problem", "optimizer"),
    [
        (x.LinesSBS(bond_dim=2), SQUARE, x.SR(minsr=True)),
        (x.SnakeSBS(bond_dim=2), SQUARE, x.Adam()),
        (x.MPS(bond_dim=2), x.Heisenberg(L=4, total_sz=0.0), x.SR()),
        (
            x.LiftedSBS(bond_dim=2),
            x.ChiralSpinLiquid(L=3, total_sz=0.5),
            x.SR(minsr=True),
        ),
        (x.LinesSBDO(bond_dim=2), x.Ising(L=3, dim=2), x.SR()),
        (x.MPDO(bond_dim=2), x.Heisenberg(L=4, total_sz=0.0), x.Adam()),
    ],
    ids=lambda v: type(v).__name__,
)
def test_strings_rule(ansatz, problem, optimizer, tmp_path):
    """Training, a continued run and the evaluation, against the plain estimators."""
    sampling = replace(SMALL, rule="strings")
    e = experiment(ansatz, problem=problem, optimizer=optimizer, sampling=sampling)
    x.train(e, root=tmp_path)
    run = x.train(replace(e, steps=2), root=tmp_path)
    assert run.step == 2
    values = x.evaluate(run, samples=32, diagonal_samples=32)["values"]
    assert all(np.isfinite(v["Mean"]) for v in values.values())

    ham, hi, lattice = problem.build()
    state = vmc.variational_state(e, hi, lattice, ham)
    fast = vmc._reusing(e, state, ham)
    # The chirality acts on three sites, and density operators need no wrapper.
    plain = ansatz.mixed or isinstance(problem, x.ChiralSpinLiquid)
    assert isinstance(fast, NetworkOperator) != plain
    np.testing.assert_allclose(
        state.expect(fast).mean, state.expect(ham).mean, rtol=1e-9, atol=1e-12
    )


@pytest.mark.parametrize("problem", [x.Heisenberg, x.XY])
def test_observables_in_a_sector(problem):
    """Those of a fixed magnetization are the blocks of those of the whole space."""
    fixed, free = problem(L=2, dim=2, total_sz=0.0), problem(L=2, dim=2)
    _, sector, lattice = fixed.build()
    _, space, _ = free.build()
    states = space.states_to_numbers(sector.all_states())
    blocks = fixed.observables(sector, lattice, complete=True)
    whole = free.observables(space, lattice, complete=True)
    assert {"cxx", "czz", "mx_squared", "mz_staggered_squared"} <= set(blocks)
    for key, op in whole.items():
        block = op.to_dense()[np.ix_(states, states)]
        if key in blocks:
            # No connected configuration may leave the sector.
            connected, elements = blocks[key].get_conn_padded(sector.all_states())
            assert np.all(connected.sum(axis=-1)[elements != 0] == 0)
            np.testing.assert_allclose(blocks[key].to_dense(), block, atol=1e-12)
        elif key in ("mx", "mx_staggered"):
            np.testing.assert_allclose(block, 0, atol=1e-12)


@pytest.mark.parametrize("total_sz", [None, 0.0])
def test_sweep_rule(total_sz, tmp_path):
    """Trained and resumed with the environments, which give the exact values of a wide boundary."""
    e = experiment(
        x.PEPS(bond_dim=2, c=4),
        problem=x.Heisenberg(L=4, dim=2, total_sz=total_sz),
        sampling=x.Sampling(rule="sweep", chains=64, samples=256),
        steps=1,
    )
    assert x.train(e, root=tmp_path).step == 1
    run = x.train(replace(e, steps=2), root=tmp_path)
    assert run.step == 2
    ham, hi, lattice = e.problem.build()
    state = vmc.variational_state(e, hi, lattice, ham)
    state.parameters = run.variables()["params"]
    exact = nk.vqs.FullSumState(hi, state.model, variables=state.variables)
    values = x.evaluate(run, samples=8192)["values"]
    observables = e.problem.observables(hi, lattice)
    for key, op in dict(
        Energy=ham, czz=observables["czz"], cxx=observables["cxx"]
    ).items():
        error = values[key]["Sigma"]
        assert abs(values[key]["Mean"] - exact.expect(op).mean.real) < 5 * error


def test_sweep_rule_of_a_density_matrix():
    """The chains keep the magnetization, and the means are those of all states with it."""
    e = experiment(
        x.PEPDO(bond_dim=2, kraus_dim=2, c=4, dtype="complex128"),
        problem=x.ChiralSpinLiquid(L=3, dim=2, total_sz=0.5),
        objective=x.Renyi(beta=0.5),
        sampling=x.Sampling(rule="sweep", chains=64, samples=64, diagonal_samples=4096),
    )
    ham, hi, lattice = e.problem.build()
    state = vmc.variational_state(e, hi, lattice, ham)
    pairs = jnp.asarray(nk.hilbert.DoubledHilbert(hi).all_states())
    rho = jnp.exp(
        nk.jax.apply_chunked(state.model.apply, (None, 0), chunk_size=2048)(
            state.variables, pairs
        )
    )
    rho = np.asarray(rho).reshape(hi.n_states, hi.n_states)
    rho = rho / np.trace(rho)
    exact = dict(
        Energy=np.trace(ham.to_dense() @ rho).real,
        Entropy=-np.log(np.sum(np.abs(rho) ** 2)),
    )
    found = dict(Energy=state.expect(ham), Entropy=annealed_entropy(state, bridges=64))
    for key, value in exact.items():
        assert abs(found[key].mean.real - value) < 5 * found[key].error_of_mean


@pytest.mark.parametrize(
    "changes",
    [
        dict(ansatz=x.MPS(bond_dim=2)),
        dict(ansatz=x.PEPS(), amplitudes="raw"),
        dict(ansatz=x.PEPDO(exact=True), objective=x.Renyi(beta=1.0)),
    ],
)
def test_sweep_rule_needs_a_peps_with_log_amplitudes(changes):
    with pytest.raises(ValueError, match="sweep"):
        x.Experiment(sampling=x.Sampling(rule="sweep"), **changes)


def test_strings_rule_needs_strings():
    for changes in (dict(ansatz=x.DiagMPS()), dict(amplitudes="raw")):
        with pytest.raises(ValueError, match="strings rule"):
            experiment(sampling=x.Sampling(rule="strings"), **changes)


@pytest.mark.parametrize("kind", [x.Adam, x.SGD, x.SR, x.DoubledSR])
@pytest.mark.parametrize("default", [x.Adam, x.SGD, x.SR, x.DoubledSR])
def test_command_line_takes_the_optimizer(default, kind, tmp_path, monkeypatch):
    chosen = []

    class Stop(Exception):
        pass

    def train(experiment, **_):
        chosen.append(experiment.optimizer)
        raise Stop

    monkeypatch.setattr(cli, "train", train)
    file = tmp_path / "default.json"
    dump(
        file,
        x.Experiment(ansatz=x.MPDO(), objective=x.Renyi(beta=1), optimizer=default()),
    )
    flag = {x.Adam: "adam", x.SGD: "sgd", x.SR: "sr", x.DoubledSR: "doubled-sr"}[kind]
    with pytest.raises(Stop):
        main(["train", str(file), f"optimizer:{flag}", "--optimizer.lr", "0.5"])
    assert chosen == [kind(lr=0.5)]


def test_command_line(tmp_path, capsys):
    config = tmp_path / "e.toml"
    config.write_text(
        'steps = 1\n[problem]\ntype = "Ising"\nL = 4\n'
        '[ansatz]\ntype = "MPS"\nbond_dim = 2\n[sampling]\nchains = 4\nsamples = 32\n'
    )
    root = ["--root", str(tmp_path)]
    main(
        [
            "train",
            str(config),
            "--steps",
            "2",
            "ansatz:mps",
            "--ansatz.bond-dim",
            "3",
            *root,
        ]
    )
    [run] = x.runs(tmp_path)
    assert run.experiment.ansatz == x.MPS(bond_dim=3)
    assert run.step == 2
    main(["evaluate", run.id, "--samples", "32", *root])
    main(["runs", *root])
    assert run.id in capsys.readouterr().out
