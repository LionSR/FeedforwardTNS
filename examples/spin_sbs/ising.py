"""One model and Hamiltonian setup for ground-state and Rényi runs."""

import jax.numpy as jnp
import netket as nk

import netketx as nkx
from netketx.driver.objectives import FreeEnergy
from netketx.driver.renyi_sr import positive_shift, renyi_sr
from netketx.models import BackflowSBS, DenseFeatures, GraphFeatures, strings

FIELD = 3.0


def system(L):
    graph = nk.graph.Square(L, pbc=False)
    hi = nk.hilbert.Spin(0.5, N=graph.n_nodes)
    return graph, hi, nk.operator.Ising(hi, graph, J=-1, h=FIELD)


class _CheckSR(nk.callbacks.AbstractCallback):
    """Stop before applying a failed update. Read a flag, not the kernel."""

    def before_parameter_update(self, step, log_data, driver):
        info = (
            driver.preconditioner.info
            if isinstance(driver, nkx.VMC_Renyi)
            else driver.info
        )
        if info["solver_failed"]:
            raise FloatingPointError(f"SR solve failed at step {step}: {info}")


def _solve_ntk(kernel, rhs):
    # VMC_SR already shifted the kernel. Check the vector without keeping
    # another copy of the kernel alive across the factorization.
    update, _ = nk.optimizer.solver.cholesky(kernel, rhs)
    return update, {"solver_failed": ~jnp.all(jnp.isfinite(update))}


def make_driver(
    *,
    L,
    pattern,
    encoder,
    bond_dim,
    beta_r,
    initial_overlap=0.0,
    **training,
):
    """Train bare or neural string-bond states; see `driver_for` for the options."""
    graph, hi, _ = system(L)
    encoders = {
        "bare": None,
        "mlp": DenseFeatures(),
        "graph": GraphFeatures(tuple(map(tuple, graph.edges()))),
    }
    model = BackflowSBS(
        hi,
        strings((L, L), pattern),
        bond_dim,
        encoders[encoder],
        kraus_dim=None if beta_r is None else 2,
        closed=pattern == "loops",
        initial_overlap=initial_overlap,
    )
    return driver_for(model, L=L, beta_r=beta_r, **training)


def driver_for(
    model,
    *,
    L,
    beta_r,
    chains,
    samples,
    seed,
    lr,
    minsr=False,
    shift=0.05,
):
    """Ground-state VMC for a log amplitude, or Rényi VMC for a log ρ̃(s, s')."""
    if L < 2 or chains < 1 or samples < chains or samples % chains:
        raise ValueError(
            "Require L >= 2 and a positive multiple of chains for samples."
        )
    if beta_r is not None and beta_r < 0:
        raise ValueError("Use nonnegative beta_r.")
    graph, hi, ham = system(L)
    opt = nk.optimizer.Sgd(learning_rate=lr)
    options = dict(n_samples=samples, seed=seed, n_discard_per_chain=5)
    if beta_r is None:
        sampler = nk.sampler.MetropolisLocal(hi, n_chains=chains)
        state = nk.vqs.MCState(sampler, model, **options)
        if minsr:
            return nk.driver.VMC_SR(
                ham,
                opt,
                variational_state=state,
                diag_shift=positive_shift(shift),
                linear_solver=_solve_ntk,
                callbacks=(_CheckSR(),),
                use_ntk=True,
                on_the_fly=True,
                mode="real",
            )
        return nk.driver.VMC(ham, opt, variational_state=state)
    q, p = nkx.sampler.renyi_samplers(hi, graph, n_chains=chains)
    state = nkx.vqs.MCMixedState(
        q,
        model,
        sampler_diag=p,
        n_samples_diag=samples,
        n_discard_per_chain_diag=5,
        **options,
    )
    return nkx.VMC_Renyi(
        ham,
        opt,
        FreeEnergy(beta_r),
        variational_state=state,
        preconditioner=renyi_sr(shift) if minsr else None,
        callbacks=(_CheckSR(),) if minsr else (),
    )
