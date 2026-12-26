"""Time evolution of an open PEPS with the integrators of NetKet and the environments of the samples."""

import warnings
from typing import Any

import jax
import jax.numpy as jnp
from netket.experimental.driver.tdvp_common import TDVPBaseDriver, odefun
from netket.optimizer.solver import cholesky
from netket.utils import struct
from netket.vqs import MCState

from .peps_sr import (
    energies_and_environments,
    sample_weights,
    sampled_cg,
    sampled_srt,
    weighted_statistics,
)

#: The time derivative of the parameters is this factor times the solution of ``S x = F``.
_FACTORS = {"imag": -1.0, "real": -1.0j}


class TDVP_PEPS(TDVPBaseDriver):
    r"""``netket.experimental.driver.TDVP`` for open PEPS, with the environments of the samples.

    It integrates the same equation of motion, with the metric ``S + diag_shift``. The metric is never
    formed, so the cost grows linearly with the number of parameters.

    A purification :math:`|\Psi(\tau)\rangle` of a thermal state is a PEPS whose site state joins the
    spin and the ancilla. Under a Hamiltonian that acts on the spins alone, imaginary time
    :math:`\tau` leads from infinite temperature to :math:`\beta = 2\tau`. Do not start from the
    product state at :math:`\tau = 0`: there the metric vanishes in the direction of most entries, the
    shift dominates, and the state cools too slowly. Apply one layer of two-site gates first.

    Args:
        operator: the generator, or a function of the time that returns it. Best a ``NetworkOperator``; its
            energies then share the contractions of the derivatives if its precision is ``jacobian_dtype``.
        state: an ``MCState`` with an open PEPS. Its chains continue from stage to stage, so with small steps
            ``n_discard_per_chain=0`` and one sweep per sample can be enough. For 4x4 spins with ``D = 6``,
            one sample per chain and Heun steps of 0.01, one sweep per stage gave the same energy at beta 2 as
            six, to 0.0005, in two fifths of the time. Steps of 0.025 with one sweep did so too.
        ode_solver: an integrator of ``netket.experimental.dynamics``.
        propagation_type: ``"imag"``, the default, or ``"real"`` for complex parameters. The default of
            NetKet's ``TDVP`` is ``"real"``.
        diag_shift: added to the diagonal of the metric.
        linear_solver: solves the system in the space of the samples, without ``cg_tol``.
        cg_tol: solve with ``sampled_cg`` to this tolerance instead, from the solution of the stage before.
            It needs no matrix of the size of the samples, so there can be more samples than parameters. With
            fewer, a small shift gives a poor velocity. Compare a new case with the direct solver: for 4x4
            spins with ``D = 6``, cooled from beta 0.5 to 2 with a shift of 1e-6, the error of the energy was
            0.028 with 1e-3 and 0.025 with the direct solver, but 0.049 when every solution started from zero.
        preconditioner: that of ``sampled_cg``, used with ``cg_tol``. The ``"blocks"`` save time in cold states:
            for 4x4 spins with ``D = 8`` and 65536 samples, the way from beta 0.5 to 3 took 1500 s instead of
            2212 s, with the same energies.
        chunk_size: number of samples per device whose environments are computed at once, by default that of
            the state.
        jacobian_dtype: as in ``VMC_SR_PEPS``.
        error_norm: ``"euclidean"``, ``"maximum"`` or a function, for integrators that adapt the step. The
            norm ``"qgt"`` of NetKet would need the metric.
    """

    propagation_type: str = struct.field(pytree_node=False, serialize=False)
    diag_shift: float = struct.field(pytree_node=False, serialize=False)
    linear_solver: Any = struct.field(pytree_node=False, serialize=False)
    cg_tol: float | None = struct.field(pytree_node=False, serialize=False)
    preconditioner: str = struct.field(pytree_node=False, serialize=False)
    chunk_size: int | None = struct.field(pytree_node=False, serialize=False)
    jacobian_dtype: Any = struct.field(pytree_node=False, serialize=False)

    def __init__(
        self,
        operator,
        state,
        ode_solver,
        *,
        propagation_type="imag",
        t0=0.0,
        diag_shift=1e-4,
        linear_solver=cholesky,
        cg_tol=None,
        preconditioner="diagonal",
        chunk_size=None,
        jacobian_dtype=None,
        error_norm="euclidean",
    ):
        if propagation_type not in _FACTORS:
            raise ValueError(f"propagation_type must be one of {list(_FACTORS)}.")
        if propagation_type == "real" and not all(
            map(jnp.iscomplexobj, jax.tree.leaves(state.parameters))
        ):
            raise ValueError("Evolution in real time needs complex parameters.")
        if error_norm == "qgt":
            raise ValueError('The metric is not formed, so error_norm cannot be "qgt".')
        self.propagation_type = propagation_type
        self.diag_shift = diag_shift
        self.linear_solver = linear_solver
        self.cg_tol = cg_tol
        self.preconditioner = preconditioner
        self.chunk_size = state.chunk_size if chunk_size is None else chunk_size
        self.jacobian_dtype = jacobian_dtype
        super().__init__(operator, state, ode_solver, t0=t0, error_norm=error_norm)


@odefun.dispatch
def odefun_peps(state: MCState, driver: TDVP_PEPS, t, w, *, stage=0):
    """The time derivative of the parameters ``w``, from new samples."""
    state.parameters = w
    state.reset()

    samples, energies, environments = energies_and_environments(
        state,
        driver.generator(t),
        chunk_size=driver.chunk_size,
        dtype=driver.jacobian_dtype,
    )
    weights = sample_weights(state, samples, chunk_size=driver.chunk_size)
    driver._loss_stats = weighted_statistics(energies, weights)
    system = (state.model, energies, environments, w, samples)
    options = dict(diag_shift=driver.diag_shift, weights=weights)
    if driver.cg_tol is None:
        update, *_ = sampled_srt(*system, solver_fn=driver.linear_solver, **options)
    else:
        # Solutions that start from zero miss the same directions at every stage, and the error accumulates.
        update, residual = sampled_cg(
            *system,
            tol=driver.cg_tol,
            start=driver._dw,
            preconditioner=driver.preconditioner,
            **options,
        )
        driver._dw = update
        # Rounding can leave the true residual a little above the tolerance.
        if residual > 2 * driver.cg_tol:
            warnings.warn(
                f"The conjugate gradients stopped at a relative residual of {residual:.1e}, above the "
                f"tolerance {driver.cg_tol:.1e}.",
                stacklevel=2,
            )
    # The update of the optimizer solves S x = 2 F.
    factor = _FACTORS[driver.propagation_type] / 2
    return jax.tree.map(lambda x: factor * x, update)
