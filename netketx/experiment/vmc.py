"""Train an experiment to its step count, or evaluate a run's checkpoint."""

from pathlib import Path

import jax
import netket as nk
import numpy as np
from flax import serialization
from msgspec.structs import replace

import netketx as nkx

from .config import dump
from .spec import (
    SR,
    DoubledSR,
    Experiment,
    FromRun,
    Identity,
    ImaginaryTime,
    Renyi,
    Resources,
    TargetEnergy,
)
from .store import ROOT, Run

IN_CHUNKS = Resources(chunk_size=8192, chunk_size_entropy=8192)
"""For evaluations, which take many samples and measure observables with many connected
configurations. A single batch of 32,768 samples on 4 x 4 sites needed up to 70 GB."""


def variational_state(experiment: Experiment, hi, lattice, ham, resources=Resources()):
    log = experiment.amplitudes == "log"
    sampling, problem = experiment.sampling, experiment.problem
    model = experiment.ansatz.module(problem, hi, log=log)
    common = dict(
        n_samples=sampling.samples,
        chunk_size=resources.chunk_size,
        seed=experiment.seed,
    )
    if not experiment.ansatz.mixed:
        sampler = sampling.pure(hi, lattice, ham, log=log, model=model)
        state = nk.vqs.MCState if log else nkx.vqs.MCStatePsi
        return state(sampler, model, **common)
    sampler, diagonal = sampling.mixed(hi, lattice, ham, log=log, model=model)
    state = nkx.vqs.MCMixedState if log else nkx.vqs.MCMixedStateRho
    return state(
        sampler,
        model,
        sampler_diag=diagonal,
        n_samples_diag=sampling.diagonal_samples,
        chunk_size_grad=resources.chunk_size_gradient,
        chunk_size_entropy=resources.chunk_size_entropy,
        **common,
    )


def _reusing(experiment: Experiment, state, ham):
    """``ham``, evaluated from the partial contractions of a pure state if possible.

    Density operators do this by themselves.
    """
    if experiment.sampling.rule not in ("strings", "sweep") or experiment.ansatz.mixed:
        return ham
    fast = nkx.operator.NetworkOperator(ham)
    try:
        fast.terms(state.model)
    except NotImplementedError:  # A term that the network does not cover.
        return ham
    return fast


def driver(experiment: Experiment, state, ham):
    optimizer, log = experiment.optimizer, experiment.amplitudes == "log"
    mixed = experiment.ansatz.mixed
    ham = _reusing(experiment, state, ham)
    if isinstance(experiment.objective, ImaginaryTime):
        return nkx.driver.ThermalITE(
            ham,
            variational_state=state,
            raw_model=experiment.ansatz.module(
                experiment.problem, ham.hilbert, log=False
            ),
            delta_beta=optimizer.lr,
            diag_shift=optimizer.diag_shift,
            iterations=experiment.objective.iterations,
            matrix_free=experiment.objective.matrix_free,
            seed=experiment.seed,
        )
    if isinstance(optimizer, SR) and log and not mixed:
        reuse = experiment.sampling.rule == "strings" and optimizer.minsr
        kind = nkx.driver.VMC_SR_Strings if reuse else nk.driver.VMC_SR
        # The solution in sample space is the only one of VMC_SR_Strings.
        options = {} if reuse else dict(use_ntk=optimizer.minsr)
        return kind(
            ham,
            optimizer.transform,
            variational_state=state,
            diag_shift=optimizer.diag_shift,
            **options,
        )
    if isinstance(optimizer, SR | DoubledSR) and optimizer.minsr:
        raise ValueError("MinSR applies to pure states with log amplitudes.")
    preconditioner = optimizer.preconditioner(log=log, mixed=mixed)
    common = dict(
        variational_state=state,
        preconditioner=preconditioner or nk.optimizer.identity_preconditioner,
    )
    if mixed:
        observable = experiment.objective.observable(ham)
        return nkx.VMC_Renyi(observable, optimizer.transform, **common)
    return nk.VMC(ham, optimizer.transform, **common)


def start(experiment: Experiment, state, root: Path):
    """Set the initial parameters that ``experiment.start`` asks for."""
    ansatz, problem = experiment.ansatz, experiment.problem
    match experiment.start:
        case Identity():
            state.parameters = ansatz.identity(state.parameters, problem)
        case FromRun(run=ref):
            source = Run.find(ref, root)
            stored = source.variables()
            shapes = jax.tree.map(np.shape, stored["params"])
            if shapes == jax.tree.map(np.shape, state.parameters):
                state.variables = serialization.from_state_dict(state.variables, stored)
            else:
                small = source.experiment.ansatz
                state.parameters = ansatz.grow(
                    small, stored["params"], state.parameters, problem
                )


def train(
    experiment: Experiment, *, root: Path = ROOT, resources: Resources = Resources()
) -> Run:
    """Run ``experiment`` until its checkpoint reaches ``experiment.steps``.

    An update that is not finite raises ``FloatingPointError``, and the last
    checkpoint remains. A failed solve does the same even if its update is finite,
    but only the paired SR of density operators reports one.
    """
    run = Run.of(experiment, root)
    run.record(experiment)
    if (done := run.step) >= experiment.steps:
        return run
    ham, hi, lattice = experiment.problem.build()
    state = variational_state(experiment, hi, lattice, ham, resources)
    if done == 0:
        start(experiment, state, root)
    callbacks = [
        nkx.callbacks.stop_on_low_acceptance,
        nkx.callbacks.StopOnFailedSolve(),
    ]
    if resources.auto_chunk:
        # The forward chunk counts amplitudes, the backward one samples.
        backward = resources.chunk_size_gradient or experiment.sampling.samples
        callbacks.append(
            nk.callbacks.AutoChunkSize(
                chunk_size=resources.chunk_size, chunk_size_bwd=backward
            )
        )
    with run.checkpointer(resources.checkpoint_every) as checkpointer:
        driver(experiment, state, ham).run(
            n_iter=experiment.steps,
            out=str(run.path / "history"),
            obs={
                key: _reusing(experiment, state, op)
                for key, op in experiment.problem.observables(hi, lattice).items()
            },
            callback=callbacks,
            checkpointer=checkpointer,
        )
    return run


def evaluate(
    run: Run,
    *,
    samples: int = 65536,
    diagonal_samples: int = 65536,
    resources: Resources = IN_CHUNKS,
) -> dict:
    """Measure the checkpoint with more samples; write and return the values.

    By default in chunks of 8,192 samples per device.
    """
    experiment = run.experiment
    sampling = replace(
        experiment.sampling, samples=samples, diagonal_samples=diagonal_samples
    )
    experiment = replace(experiment, sampling=sampling)
    problem = experiment.problem
    ham, hi, lattice = problem.build()
    state = variational_state(experiment, hi, lattice, ham, resources)
    state.variables = serialization.from_state_dict(state.variables, run.variables())

    values = {"Energy": state.expect(_reusing(experiment, state, ham))}
    if experiment.ansatz.mixed:
        direct = experiment.sampling.rule == "direct"
        values["Entropy"], values["Purity"] = (
            _exact_entropy(state) if direct else state.entropy()
        )
        sampled = isinstance(state.sampler, nk.sampler.MetropolisSampler)
        if experiment.amplitudes == "log" and sampled:
            # The direct estimator needs e^{S₂} samples; this one scales with S₂.
            values["Entropy"] = nkx.vqs.annealed_entropy(state, seed=experiment.seed)
        if isinstance(experiment.objective, Renyi | TargetEnergy):
            values["FreeEnergy"] = experiment.objective.observable(ham).from_stats(
                values["Energy"], values["Entropy"]
            )
    for key, op in problem.observables(hi, lattice, complete=True).items():
        values[key] = state.expect(_reusing(experiment, state, op))

    result = {
        "step": run.step,
        "samples": samples,
        "diagonal_samples": diagonal_samples if experiment.ansatz.mixed else None,
        "values": {key: _record(stats) for key, stats in values.items()},
    }
    if isinstance(experiment.objective, ImaginaryTime):
        result["beta"] = result["step"] * experiment.optimizer.lr
    dump(run.path / "evaluation.json", result)
    return result


def _exact_entropy(state) -> tuple[nk.stats.Stats, nk.stats.Stats]:
    """S₂ and tr ρ² of an open MPDO, from exact contractions of both traces."""
    squared = state.sampler.log_norm(state.variables)
    trace = nkx.sampler.DirectSampler(state.model, diagonal=True).log_norm(
        state.variables
    )
    log_purity = squared - 2 * trace
    return tuple(
        nk.stats.Stats(mean=value, error_of_mean=0.0, variance=0.0)
        for value in (-log_purity, np.exp(log_purity))
    )


def _record(stats: nk.stats.Stats) -> dict:
    """JSON numbers; observables are Hermitian, so the imaginary part is noise."""
    return {key: float(np.real(value)) for key, value in stats.to_dict().items()}
