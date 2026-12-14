from math import isqrt

import jax.numpy as jnp
import netket as nk
import numpy as np

import netketx as nkx

from .misc import get_ham_name


def generate_powers_of_2(N):
    return [2**i for i in range(2, (N - 1).bit_length())] + [N]


def get_ham_notebook(
    problem, N, params, pbc, totsz=None, sign_rule=True, dtype=jnp.float64
):
    """Use the same geometry, couplings and historical file labels as the CLI."""
    dim = 2 if problem.endswith("2D") else 1
    L = isqrt(N) if dim == 2 else N
    if L**dim != N:
        raise ValueError("A square lattice requires a square number of sites.")
    ham_name = get_ham_name(problem, N, params, pbc, totsz, sign_rule)
    if problem == "CSL2D":
        if pbc:
            raise ValueError("The Glasser chiral Hamiltonian uses open boundaries.")
        ham, hi, lattice = nkx.operator.chiral_spin_liquid(
            L, J=params[0], Jc=params[1], total_sz=totsz
        )
        return ham, hi, lattice, ham_name

    order = 2 if problem.startswith("J1J2") else 1
    lattice = nk.graph.Hypercube(length=L, n_dim=dim, pbc=pbc, max_neighbor_order=order)
    hi = nk.hilbert.Spin(s=0.5, N=N, total_sz=totsz)
    if problem == "niIsing1D":
        J, hx, hz = params
        ham, hi = nkx.operator.quantum_ising(N, J=J, hx=hx, hz=hz, pbc=pbc)
    elif problem.startswith("Ising"):
        J, h = params
        ham = nk.operator.Ising(hi, lattice, J=J, h=h, dtype=dtype)
    elif problem.startswith("XY"):
        ham = nkx.operator.XY(hi, lattice, J=params[0])
    else:
        J = list(params) if order == 2 else params[0]
        if order == 2 and isinstance(sign_rule, bool):
            sign_rule = [sign_rule, False]  # Staggered gauge affects only NN bonds.
        ham = nk.operator.Heisenberg(hi, lattice, J=J, sign_rule=sign_rule)
    return ham, hi, lattice, ham_name


def get_sampler_mixed_notebook(
    problem, hi, hi_hi, g, n_chains, n_chains_diag, log_mode=False, total_sz=None
):
    from netketx.sampler.rules import (
        CustomLocalExchangeRule,
        CustomLocalRule,
        LocalExchangeRule,
    )

    if log_mode:
        from netket import optimizer
        from netket.sampler import MetropolisLocal, MetropolisSampler

        from netketx.vqs import MCMixedState
    else:
        from netketx import optimizer
        from netketx.sampler import MetropolisLocal, MetropolisSampler
        from netketx.vqs import MCMixedStateRho as MCMixedState

    if "Ising" in problem:
        sa = MetropolisSampler(
            hi_hi, CustomLocalRule(), n_chains=n_chains, dtype=np.int8
        )
        sa_diag = MetropolisLocal(
            hi, n_chains=n_chains_diag, machine_pow=1, dtype=np.int8
        )
    elif any(x in problem for x in ["Heis", "XY", "J1J2", "CSL2D"]):
        sa_graph = nkx.sampler.rules.DoubledGraphSym(g)
        sa = MetropolisSampler(
            hi_hi,
            CustomLocalExchangeRule(graph=sa_graph, d_max=2),
            n_chains=n_chains,
            dtype=np.int8,
        )
        sa_diag = MetropolisSampler(
            hi,
            LocalExchangeRule(graph=g, d_max=2),
            n_chains=n_chains_diag,
            machine_pow=1,
            dtype=np.int8,
        )
    else:
        raise ValueError(f"Unknown problem type: {problem}")

    return sa, sa_diag, MCMixedState, optimizer


def get_sampler_pure_notebook(problem, hi, g, n_chains, log_mode=False, total_sz=None):
    from netketx.sampler.rules import LocalExchangeRule

    if log_mode:
        from netket import optimizer
        from netket.sampler import (
            MetropolisExchange,
            MetropolisLocal,
            MetropolisSampler,
        )
        from netket.vqs import MCState
    else:
        from netketx import optimizer
        from netketx.sampler import (
            MetropolisExchange,
            MetropolisLocal,
            MetropolisSampler,
        )
        from netketx.vqs import MCStatePsi as MCState

        # from netketx.optimizer.qgt import QGTJacobianPyTree, QGTJacobianDense

    if "Ising" in problem:
        sa = MetropolisLocal(hi, n_chains=n_chains, dtype=np.int8)
    elif any(x in problem for x in ["Heis", "XY", "J1J2", "CSL2D"]):
        if hi.constrained:
            sa = MetropolisExchange(hi, graph=g, n_chains=n_chains, dtype=np.int8)
        else:
            sa = MetropolisSampler(
                hi,
                LocalExchangeRule(graph=g, d_max=2),
                n_chains=n_chains,
                dtype=np.int8,
            )
    else:
        raise ValueError(f"Unknown problem type: {problem}")

    return sa, MCState, optimizer
