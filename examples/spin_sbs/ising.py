"""One model and Hamiltonian setup for ground-state and Rényi runs."""

import netket as nk
import netketx as nkx

from netketx.models import BackflowSBS, DenseFeatures, GraphFeatures, strings


FIELD = 3.0


def system(L):
    graph = nk.graph.Square(L, pbc=False)
    hi = nk.hilbert.Spin(0.5, N=graph.n_nodes)
    return graph, hi, nk.operator.Ising(hi, graph, J=-1, h=FIELD)


def make_driver(
    *,
    L,
    pattern,
    encoder,
    bond_dim,
    beta_r,
    chains,
    samples,
    seed,
    lr,
    minsr=False,
    shift=0.05,
    initial_overlap=0.0,
):
    if L < 2 or chains < 1 or samples < chains or samples % chains:
        raise ValueError(
            "Require L >= 2 and a positive multiple of chains for samples."
        )
    if beta_r is not None and beta_r < 0:
        raise ValueError("Use nonnegative beta_r.")
    graph, hi, ham = system(L)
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
                diag_shift=shift,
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
    preconditioner = None
    if minsr:
        from netketx.driver.renyi_sr import RenyiMinSR

        preconditioner = RenyiMinSR(shift)
    return nkx.VMC_Renyi(
        ham,
        opt,
        variational_state=state,
        beta_mode=True,
        multiplier=beta_r,
        preconditioner=preconditioner,
    )
