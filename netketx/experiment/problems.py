"""Spin-1/2 Hamiltonians on an L-site chain or an L x L square lattice."""

from functools import partial
from itertools import combinations
from typing import ClassVar, Literal

import jax.numpy as jnp
import netket as nk
import numpy as np
from netket.operator.spin import sigmax, sigmay, sigmaz

import netketx as nkx

from .config import Choice


class Problem(Choice):
    L: int = 10
    """Sites per side."""
    dim: Literal[1, 2] = 1
    pbc: bool = False
    neighbors: ClassVar[int] = 1
    total_sz: ClassVar[float | None] = None
    """Problems that conserve Sᶻ turn this into a field."""

    @property
    def n_sites(self) -> int:
        return self.L**self.dim

    def lattice(self) -> nk.graph.Graph:
        return nk.graph.Hypercube(
            self.L, n_dim=self.dim, pbc=self.pbc, max_neighbor_order=self.neighbors
        )

    def hilbert(self) -> nk.hilbert.Spin:
        return nk.hilbert.Spin(0.5, self.n_sites, total_sz=self.total_sz)

    def hamiltonian(self, hi, lattice) -> nk.operator.DiscreteOperator:
        raise NotImplementedError

    def build(self):
        """The Hamiltonian as a JAX operator, its Hilbert space and the lattice."""
        lattice, hi = self.lattice(), self.hilbert()
        return _jax(self.hamiltonian(hi, lattice)), hi, lattice

    def observables(self, hi, lattice, *, complete=False) -> dict:
        """Magnetizations and bond correlations; ``complete`` adds squares (slow).

        A fixed ``total_sz`` leaves out the transverse magnetizations, which vanish, and
        takes the part of σˣσˣ that conserves Sᶻ. The rest leaves the sector, where a
        model still returns an amplitude, and would add a wrong contribution. The y
        observables are left out too: their conserving parts equal those of x.
        """
        # Checkerboard sign on the square lattice, not alternating flattened labels.
        signs = [(-1) ** (i // self.L + i % self.L) for i in range(self.n_sites)]
        axes = [("z", sigmaz)]
        obs = {}
        if self.total_sz is None:
            axes.insert(0, ("x", sigmax))
            if complete and isinstance(self, XY):
                axes.append(("y", partial(sigmay, dtype=jnp.complex128)))
        else:
            obs["cxx"] = _flips(hi, lattice.edges())
            if complete:
                pairs = list(combinations(range(self.n_sites), 2))
                weights = [2 * signs[i] * signs[j] for i, j in pairs]
                obs["mx_squared"] = _flips(hi, pairs, 2) + self.n_sites
                obs["mx_staggered_squared"] = _flips(hi, pairs, weights) + self.n_sites
        for axis, op in axes:
            ops = [op(hi, i) for i in range(self.n_sites)]
            total = sum(ops)
            staggered = sum(s * o for s, o in zip(signs, ops, strict=True))
            obs[f"m{axis}"] = total
            obs[f"m{axis}_staggered"] = staggered
            obs[f"c{axis}{axis}"] = sum(ops[i] @ ops[j] for i, j in lattice.edges())
            if complete:
                obs[f"m{axis}_squared"] = total @ total
                obs[f"m{axis}_staggered_squared"] = staggered @ staggered
        return {key: _jax(op) for key, op in obs.items()}


def _flips(hi, pairs, weights=1):
    """Σ w σˣσˣ over ``pairs`` without the elements that change Sᶻ: exchanges of opposite spins."""
    exchange = np.zeros((4, 4))
    exchange[1, 2] = exchange[2, 1] = 1
    matrices = [w * exchange for w in np.broadcast_to(weights, len(pairs))]
    return nk.operator.LocalOperator(hi, matrices, pairs)


def _jax(op):
    return (
        op if isinstance(op, nk.operator.DiscreteJaxOperator) else op.to_jax_operator()
    )


class Ising(Problem):
    """J Σ σᶻσᶻ − h Σ σˣ."""

    J: float = 1.0
    h: float = 1.0

    def hamiltonian(self, hi, lattice):
        return nk.operator.Ising(hi, lattice, J=self.J, h=self.h)


class TiltedIsing(Problem):
    """The non-integrable Ising chain in a tilted field (hx, hz)."""

    J: float = 1.0
    hx: float = -1.05
    hz: float = 0.5

    def __post_init__(self):
        if self.dim != 1:
            raise ValueError("TiltedIsing is a chain: dim must be 1.")

    def hamiltonian(self, hi, lattice):
        ham, _ = nkx.operator.quantum_ising(
            self.L, J=self.J, hx=self.hx, hz=self.hz, pbc=self.pbc
        )
        return ham


class Heisenberg(Problem):
    J: float = 1.0
    sign_rule: bool | None = None
    """Marshall sign; None lets NetKet decide from the lattice."""
    total_sz: float | None = None

    def hamiltonian(self, hi, lattice):
        return nk.operator.Heisenberg(hi, lattice, J=self.J, sign_rule=self.sign_rule)


class J1J2(Problem):
    J1: float = 1.0
    J2: float = 0.0
    sign_rule: bool = False
    """Marshall sign on the nearest-neighbour bonds only."""
    total_sz: float | None = None
    neighbors: ClassVar[int] = 2

    def hamiltonian(self, hi, lattice):
        return nk.operator.Heisenberg(
            hi, lattice, J=[self.J1, self.J2], sign_rule=[self.sign_rule, False]
        )


class XY(Problem):
    J: float = 1.0
    total_sz: float | None = None

    def hamiltonian(self, hi, lattice):
        return nkx.operator.XY(hi, lattice, J=self.J)


class ChiralSpinLiquid(Problem):
    """Heisenberg plus scalar chirality on an open square (Glasser et al.)."""

    dim: Literal[1, 2] = 2
    J: float = 1.0
    Jc: float = 1.0
    total_sz: float | None = 0.0

    def __post_init__(self):
        if self.dim != 2 or self.pbc:
            raise ValueError(
                "ChiralSpinLiquid lives on an open square: dim=2, pbc=False."
            )

    def build(self):
        ham, hi, lattice = nkx.operator.chiral_spin_liquid(
            self.L, J=self.J, Jc=self.Jc, total_sz=self.total_sz
        )
        return _jax(ham), hi, lattice

    def observables(self, hi, lattice, *, complete=False):
        obs = super().observables(hi, lattice, complete=complete)
        if complete:
            obs["chirality"] = _jax(nkx.operator.obs_chiral(self.L, hi))
        return obs


type AnyProblem = Ising | TiltedIsing | Heisenberg | J1J2 | XY | ChiralSpinLiquid
