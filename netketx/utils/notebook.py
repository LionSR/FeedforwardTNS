import netket as nk
import netketx as nkx
from math import isqrt

import numpy as np
import jax.numpy as jnp


def generate_powers_of_2(N):
    powers_list = [2**i for i in range(2, int(N.bit_length()))]
    return powers_list if powers_list[-1] == N else powers_list + [N]


def get_ham_notebook(problem, N, params, pbc, totsz=None, sign_rule=True, dtype=jnp.float64):
    hi = nk.hilbert.Spin(s=1 / 2, N=N, total_sz=totsz)
    L = isqrt(N) if "2D" in problem else N
    n_dim = 2 if "2D" in problem else 1

    if "niIsing" in problem:
        J, hx, hz = params
        lattice = nk.graph.Hypercube(length=L, n_dim=n_dim, pbc=pbc)
        ham, hi = nkx.operator.quantum_ising(N, J=J, hx=hx, hz=hz, pbc=pbc)
        ham_name = f"{problem}pbc{pbc}J{J}hx{hx}hz{hz}N{N}"
    if "Ising" in problem:
        J, h = params
        lattice = nk.graph.Hypercube(length=L, n_dim=n_dim, pbc=pbc)
        ham = nk.operator.Ising(hilbert=hi, graph=lattice, J=J, h=h, dtype=dtype)
        ham_name = f"{problem}pbc{pbc}J{J}h{h}N{N}"
    elif "Heis" in problem:
        J = params[0]
        lattice = nk.graph.Hypercube(length=L, n_dim=n_dim, pbc=pbc)
        ham = nk.operator.Heisenberg(hilbert=hi, graph=lattice, sign_rule=sign_rule, J=J)
        ham_name = f"{problem}pbc{pbc}sign{sign_rule}totsz{totsz}J{J}N{N}"
    elif "XY" in problem:
        J = params[0]
        lattice = nk.graph.Hypercube(length=L, n_dim=n_dim, pbc=pbc)
        ham = nkx.operator.XY(hilbert=hi, graph=lattice, J=J)
        ham_name = f"{problem}pbc{pbc}totsz{totsz}J{J}N{N}"
    elif "J1J2" in problem:
        J1, J2 = params
        lattice = nk.graph.Square(L, max_neighbor_order=2)
        ham = nk.operator.Heisenberg(hilbert=hi, graph=lattice, J=[J1, J2], sign_rule=sign_rule)
        ham_name = f"{problem}pbc{pbc}sign{sign_rule}totsz{totsz}J1{J1}J2{J2}N{N}"
    elif "CSL2D" in problem:
        J, Jc = params
        ham, hi, lattice = nkx.operator.chiral_spin_liquid(L, J=J, Jc=Jc, total_sz=totsz)
        ham_name = f"{problem}pbc{pbc}totsz{totsz}J{J}Jc{Jc}N{N}"
    else:
        raise ValueError(f"Unknown problem type: {problem}")

    return ham, hi, lattice, ham_name


def get_sampler_mixed_notebook(problem, hi, hi_hi, g, n_chains, n_chains_diag, log_mode=False, total_sz=None):
    from netketx.sampler.rules import CustomLocalRule, LocalExchangeRule, CustomLocalExchangeRule

    if log_mode:
        from netket.sampler import MetropolisSampler, MetropolisLocal, MetropolisExchange
        from netketx.vqs import MCMixedState
        from netket import optimizer
    else:
        from netketx.sampler import MetropolisSampler, MetropolisLocal, MetropolisExchange
        from netketx.vqs import MCMixedStateRho as MCMixedState
        from netketx import optimizer

    if "Ising" in problem:
        sa = MetropolisSampler(hi_hi, CustomLocalRule(), n_chains=n_chains, dtype=np.int8)
        sa_diag = MetropolisLocal(hi, n_chains=n_chains_diag, dtype=np.int8)
    elif any(x in problem for x in ["Heis", "XY", "J1J2", "CSL2D"]):
        sa_graph = nkx.sampler.rules.DoubledGraphSym(g)
        sa = MetropolisSampler(hi_hi, CustomLocalExchangeRule(graph=sa_graph, d_max=2), n_chains=n_chains, dtype=np.int8)
        sa_diag = MetropolisSampler(hi, LocalExchangeRule(graph=g, d_max=2), n_chains=n_chains_diag, dtype=np.int8)
    else:
        raise ValueError(f"Unknown problem type: {problem}")

    return sa, sa_diag, MCMixedState, optimizer


def get_sampler_pure_notebook(problem, hi, g, n_chains, log_mode=False, total_sz=None):
    from netketx.sampler.rules import CustomLocalRule, LocalExchangeRule, CustomLocalExchangeRule

    if log_mode:
        from netket.sampler import MetropolisSampler, MetropolisLocal, MetropolisExchange
        from netket.vqs import MCState
        from netket import optimizer

        # from netket.optimizer.qgt import QGTJacobianPyTree, QGTJacobianDense
    else:
        from netketx.sampler import MetropolisSampler, MetropolisLocal, MetropolisExchange
        from netketx.vqs import MCStatePsi as MCState
        from netketx import optimizer

        # from netketx.optimizer.qgt import QGTJacobianPyTree, QGTJacobianDense

    if "Ising" in problem:
        sa = MetropolisLocal(hi, n_chains=n_chains, dtype=np.int8)
    elif any(x in problem for x in ["Heis", "XY", "J1J2", "CSL2D"]):
        if total_sz is None:
            sa = MetropolisSampler(hi, LocalExchangeRule(graph=g, d_max=2), n_chains=n_chains, dtype=np.int8)
        elif total_sz == 0:
            sa = MetropolisExchange(hi, graph=g, n_chains=n_chains, dtype=np.int8)
        else:
            sa = MetropolisSampler(hi, LocalExchangeRule(graph=g, d_max=2), n_chains=n_chains, dtype=np.int8)
    else:
        raise ValueError(f"Unknown problem type: {problem}")

    return sa, MCState, optimizer
