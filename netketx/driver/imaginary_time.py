"""Projected thermal evolution of a density operator, not its purification.

Adapted from Nys, Denis & Carleo, Phys. Rev. B 109, 235120 (2024), App. B.
A thermofield amplitude evolves on the left by exp(-Δβ H/2). Its reduced
matrix therefore evolves on *both* sides. Here the variational manifold and
projection metric are those of vectorized density matrices.
"""

from functools import partial
from math import comb, log

import jax
import jax.numpy as jnp
import jax.scipy as jsp
import netket as nk
from jax.flatten_util import ravel_pytree
from netket._src.callbacks.auto_chunk_size import get_forward_operator
from netket.hilbert.constraint import SumConstraint
from netket.utils import struct

from netketx.models import MPDOOpen, MPDOPeriodic
from netketx.models._chain import contract, open_chain_mixed_bonds
from netketx.operator.bonds import bond_matrices

from .renyi_sr import positive_shift


@partial(jax.jit, static_argnames=("hi", "count"))
def _prior(hi, key, count):
    """Draw (s,t) with q ∝ N^(-Hamming(s,t)); return 1/√q up to scale."""
    n = hi.size
    row_key, flip_key, rank_key = jax.random.split(key, 3)
    row = hi.random_state(row_key, size=count, dtype=jnp.int8)
    if hi.constraint is None:
        flip = jax.random.bernoulli(flip_key, 1 / (n + 1), row.shape)
    else:
        # Condition the same prior on fixed total Sz. Draw the number k of
        # exchanges, then uniformly choose k sites of each sign without replacement.
        up = (n + hi.constraint.sum_value) // 2
        logits = jnp.array(
            [
                log(comb(up, k) * comb(n - up, k)) - 2 * k * log(n)
                for k in range(min(up, n - up) + 1)
            ]
        )
        k = jax.random.categorical(flip_key, logits, shape=(count, 1))
        scores = jax.random.uniform(rank_key, row.shape)
        ranks = jnp.argsort(jnp.argsort(scores + row, axis=1), axis=1)
        flip = jnp.where(row < 0, ranks, ranks - (n - up)) < k
    col = jnp.where(flip, -row, row)
    distance = flip.sum(axis=1)
    return jnp.concatenate((row, col), axis=1), jnp.exp(0.5 * log(n) * distance)


def _generator(ham, rho, pairs):
    """Entries of (Hρ + ρH)/2, requiring only the physical connections of H."""
    s, t = jnp.split(pairs, 2, axis=-1)
    sp, left = ham.get_conn_padded(s)
    tp, right = ham.get_conn_padded(t)
    rows = jnp.concatenate((sp, jnp.broadcast_to(t[:, None], sp.shape)), axis=-1)
    cols = jnp.concatenate((jnp.broadcast_to(s[:, None], tp.shape), tp), axis=-1)
    # get_conn_padded(t) gives H[t,t'], whereas right multiplication uses H[t',t].
    elements = jnp.concatenate((left, right.conj()), axis=1)
    connected = jnp.concatenate((rows, cols), axis=1).reshape(-1, pairs.shape[1])
    return (elements * rho(connected).reshape(elements.shape)).sum(axis=1) / 2


def _bond_generator(model, variables, bonds, pairs):
    """``_generator`` of an open MPDO and a nearest-neighbour H in two passes over the chain.

    Both matrices are Hermitian, so (ρH)(s,t) is the conjugate of (Hρ)(t,s). Nothing is
    divided by ρ(s,t), which can vanish. ``bonds`` are the ``bond_matrices`` of H.
    """
    tensors = model.apply(variables, method=model.chain), bonds
    (s, t), _ = model.labels(pairs)
    left, right = (
        contract(open_chain_mixed_bonds, tensors, *labels, log=False)[0]
        for labels in ((s, t), (t, s))
    )
    return (left + right.conj()) / 2


def _ising_mpdo(model, variables, ham, pairs, evaluate):
    """Sum all single-spin flips with one directional derivative, O(N) sites.

    The couplings are diagonal and may connect any sites, as on a square lattice.

    Replacing every physical tensor A[s] by A[s]+ε A[1-s] gives the sum
    over insertions on both layers at first order in real ε. Differentiate
    the stored parameters (offsets are constant) along the *actual* tensors.
    """
    if isinstance(model, MPDOOpen):
        left, middle, right = model.apply(variables, method=model.chain)
        tangent = dict(
            left_tensors=left[::-1],
            middle_tensors=middle[:, ::-1],
            right_tensors=right[::-1],
        )
    else:
        chain = model.apply(variables, method=model.chain)
        period = variables["params"]["tensors"].shape[0]
        tangent = dict(tensors=chain[:period, ::-1])
    initial, flips = jax.jvp(
        lambda p: evaluate({**variables, "params": p}, pairs),
        (variables["params"],),
        (tangent,),
    )
    # Only matrix elements are used: XLA eliminates the connected states.
    _, elements = ham.get_conn_padded(pairs.reshape(-1, ham.hilbert.size))
    diagonal = elements[:, 0].reshape(-1, 2).mean(axis=1)
    action = diagonal * initial
    if elements.shape[1] > 1:
        action = action + elements[0, 1] * flips / 2
    return initial, action


def _channels(x):
    """Real coordinates with the real part of the Hermitian inner product."""
    if jnp.iscomplexobj(x):
        return jnp.stack((x.real, x.imag), axis=1).reshape(-1)
    return x


def _solve(jac, residual, shift):
    """Damped least squares in the smaller of parameter and sample space."""
    # Form the normal equations in double precision when available. Adding
    # a small shift to an already rounded float32 Gram does not regularize it.
    dtype = jax.dtypes.canonicalize_dtype(jnp.float64)
    jac = jac.astype(dtype)
    residual = residual.astype(dtype)
    dual = jac.shape[0] < jac.shape[1]
    gram = jac @ jac.T if dual else jac.T @ jac
    gram = gram.at[jnp.diag_indices(gram.shape[0])].add(shift)
    rhs = residual if dual else jac.T @ residual
    solution = jsp.linalg.solve(gram, rhs, assume_a="pos")
    return jac.T @ solution if dual else solution


def _amplitude_scale(values):
    # Scale before squaring: entries of I/2**64 are finite in float32, but
    # their squared magnitudes are below the normal range.
    return jnp.maximum(jnp.max(jnp.abs(values.real)), jnp.max(jnp.abs(values.imag)))


def _matrix_free_step(
    apply, parameters, pairs, weights, v, target, amplitude, norm, shift, chunk_size
):
    """Use a streamed JVP/VJP for JᵀJ, with at most one chunk of AD intermediates."""
    size = min(chunk_size or 64, len(pairs))
    pad = (-len(pairs)) % size
    pairs = jnp.pad(pairs, ((0, pad), (0, 0)), mode="edge")
    weights = jnp.pad(weights, (0, pad))
    pairs = pairs.reshape(-1, size, pairs.shape[-1])
    weights = weights.reshape(-1, size)
    n_channels = target.shape[1]
    v = jnp.pad(v, (0, n_channels * pad))
    target = jnp.pad(target.reshape(-1), (0, n_channels * pad))

    def linear_model(p, batch, w):
        x = apply(p, batch) / amplitude
        return _channels((w / norm) * x)

    def tangent(x):
        def push(batch, w):
            return jax.jvp(lambda p: linear_model(p, batch, w), (parameters,), (x,))[1]

        return jax.lax.map(lambda inputs: push(*inputs), (pairs, weights)).reshape(-1)

    def transpose(y):
        def add(total, inputs):
            batch, w, cotangent = inputs
            _, pull = jax.vjp(lambda p: linear_model(p, batch, w), parameters)
            return total + pull(cotangent)[0], None

        return jax.lax.scan(
            add, jnp.zeros_like(parameters), (pairs, weights, y.reshape(len(pairs), -1))
        )[0]

    def orthogonal(x):
        return x - v * (v @ x)

    def metric(x):
        return transpose(orthogonal(tangent(x))) + shift * x

    rhs = transpose(orthogonal((target - v).astype(v.dtype)))
    step, _ = jsp.sparse.linalg.cg(metric, rhs, tol=1e-5, maxiter=500)
    residual = jnp.linalg.norm(metric(step) - rhs)
    converged = residual <= 1e-4 * jnp.linalg.norm(rhs)
    return jnp.where(converged, step, jnp.nan)


@partial(jax.jit, static_argnames=("model", "iterations", "chunk_size", "matrix_free"))
def _project(
    model,
    variables,
    ham,
    pairs,
    weights,
    delta_beta,
    shift,
    iterations,
    chunk_size,
    matrix_free=False,
    bonds=None,
):
    """Fit a fixed first-order target by Gauss-Newton on unit Hilbert-Schmidt vectors.

    For Hermitian matrices the inner product is real (implicitly include the
    conjugate of each sample). Maximizing the normalized overlap is equivalent
    to minimizing infidelity near unit overlap. Differentiate raw entries, not
    log ρ: even an exactly zero entry can have a nonzero tangent at β=0.
    ``bonds`` are the ``bond_matrices`` of ``ham`` if the model is an open MPDO.
    """
    apply = model.apply
    evaluate = nk.jax.apply_chunked(apply, in_axes=(None, 0), chunk_size=chunk_size)
    if isinstance(ham, nk.operator.IsingJax) and isinstance(
        model, (MPDOOpen, MPDOPeriodic)
    ):
        initial, action = _ising_mpdo(model, variables, ham, pairs, evaluate)
    elif bonds is not None:
        action_on = nk.jax.apply_chunked(
            partial(_bond_generator, model, variables, bonds),
            in_axes=0,
            chunk_size=chunk_size,
        )
        initial, action = evaluate(variables, pairs), action_on(pairs)
    else:
        rho = partial(evaluate, variables)
        # Chunk over source pairs as well as over contractions: do not build
        # all the connected configurations at once for sparse Hamiltonians.
        action_on = nk.jax.apply_chunked(
            partial(_generator, ham, rho), in_axes=0, chunk_size=chunk_size
        )
        initial, action = rho(pairs), action_on(pairs)
    weights = weights.astype(initial.real.dtype)
    amplitude = _amplitude_scale(initial)
    u = weights * (initial / amplitude)
    norm = jnp.linalg.norm(u)
    u = u / norm
    g = (weights / norm) * (action / amplitude)
    # Remove the radial component: invariant to adding a constant to H.
    target = u - delta_beta * (g - u * jnp.vdot(u, g).real)
    target = target / jnp.linalg.norm(target)

    # A real-valued manifold cannot fit the imaginary part of a complex target.
    target = _channels(target if jnp.iscomplexobj(initial) else target.real)
    params = variables["params"]
    model_state = {k: v for k, v in variables.items() if k != "params"}
    real, reassemble = nk.jax.tree_to_real(params)
    theta, unravel = ravel_pytree(real)

    def flat_apply(flat, batch):
        current = reassemble(unravel(flat))
        return apply({**model_state, "params": current}, batch)

    def correction(_, change):
        flat = theta + change
        current = reassemble(unravel(flat))
        values = evaluate({**model_state, "params": current}, pairs)
        n_channels = 2 if jnp.iscomplexobj(values) else 1
        amplitude = _amplitude_scale(values)
        values = weights * (values / amplitude)
        norm = jnp.linalg.norm(values)
        v = _channels(values / norm)
        if matrix_free:
            step = _matrix_free_step(
                flat_apply,
                flat,
                pairs,
                weights,
                v,
                target.reshape(-1, n_channels),
                amplitude,
                norm,
                shift,
                chunk_size,
            )
        else:
            jac = nk.jax.jacobian(
                apply,
                current,
                pairs,
                model_state,
                mode="complex" if n_channels == 2 else "real",
                dense=True,
                chunk_size=chunk_size,
            )
            jac = (weights / norm)[:, None] * (jac.reshape(len(pairs), -1) / amplitude)
            jac = jac.reshape(-1, theta.size)
            jac = jac - v[:, None] * (v @ jac)
            step = _solve(jac, target - v, shift)
        return change + step.astype(change.dtype)

    change = jax.lax.fori_loop(
        0,
        iterations,
        correction,
        jnp.zeros_like(theta),
    )
    return reassemble(unravel(change)), jnp.isfinite(change).all()


class ThermalITE(nk.driver.AbstractDynamicsDriver):
    """Advance β by a fixed step, fitting the density matrix up to overall scale.

    Pass the raw version of the state's model as 'raw_model', including for
    log states. The diagonal sampler measures physical observables. The fit
    always uses a full-support proposal: sampling only |ρ|² can miss new entries.
    """

    _ham: nk.operator.DiscreteJaxOperator = struct.field(
        pytree_node=False, serialize=False
    )
    _raw_model: object = struct.field(pytree_node=False, serialize=False)
    _bonds: object = struct.field(pytree_node=False, serialize=False)
    _delta_beta: float
    _shift: float
    _iterations: int
    _seed: int
    _matrix_free: bool

    def __init__(
        self,
        hamiltonian,
        *,
        variational_state,
        raw_model,
        delta_beta,
        diag_shift=0.01,
        iterations=2,
        seed=0,
        matrix_free=False,
    ):
        super().__init__(variational_state, minimized_quantity_name="Energy")
        if not 0 < delta_beta < float("inf"):
            raise ValueError("Imaginary time needs a finite, positive Δβ.")
        if iterations < 1:
            raise ValueError("Use iterations >= 1.")
        if not isinstance(variational_state, nk.vqs.MCMixedState):
            raise TypeError("ThermalITE requires a mixed variational state.")
        hamiltonian = hamiltonian.collect()
        hi = hamiltonian.hilbert
        if hi != variational_state.hilbert.physical or not hamiltonian.is_hermitian:
            raise ValueError(
                "ThermalITE needs a Hermitian Hamiltonian on the physical Hilbert space."
            )
        if not (
            isinstance(hi, nk.hilbert.Spin)
            and hi.local_size == 2
            and (hi.constraint is None or isinstance(hi.constraint, SumConstraint))
        ):
            raise TypeError(
                "The ThermalITE prior supports spin-1/2 and fixed-Sz sectors."
            )
        if not isinstance(hamiltonian, nk.operator.DiscreteJaxOperator):
            hamiltonian = hamiltonian.to_jax_operator()
        self._ham = hamiltonian
        self._raw_model = raw_model
        one_chain = isinstance(raw_model, MPDOOpen) and raw_model.length == hi.size
        self._bonds = bond_matrices(hamiltonian) if one_chain else None
        self._delta_beta = delta_beta
        self._shift = positive_shift(diag_shift)
        self._iterations = iterations
        self._seed = seed
        self._matrix_free = matrix_free

    @property
    def dt(self):
        return self._delta_beta

    @property
    def chunk_size_bwd(self) -> int | None:
        """Chunk of the projection; nk.callbacks.AutoChunkSize tunes it."""
        return getattr(self.state, "chunk_size_grad", None)

    @chunk_size_bwd.setter
    def chunk_size_bwd(self, value: int | None):
        self.state.chunk_size_grad = value

    def compute_loss_and_update(self):
        state = self.state
        key = jax.random.fold_in(jax.random.key(self._seed), self.step_count)
        pairs, weights = _prior(self._ham.hilbert, key, state.n_samples)
        delta, finite = _project(
            self._raw_model,
            state.variables,
            self._ham,
            pairs,
            weights,
            self.dt,
            self._shift,
            self._iterations,
            self.chunk_size_bwd or state.chunk_size,
            self._matrix_free,
            self._bonds,
        )
        if not finite:
            raise FloatingPointError(
                "Imaginary-time projection failed; check sample support, Δβ, and SR shift."
            )
        return state.expect(self._ham), delta

    def _log_additional_data(self, log_dict):
        super()._log_additional_data(log_dict)
        log_dict["Beta"] = self.t
        acceptance = getattr(self.state.diagonal.sampler_state, "acceptance", None)
        if acceptance is not None:
            log_dict["acceptance_diag"] = acceptance


@get_forward_operator.dispatch
def _forward_operator(driver: ThermalITE):
    return driver._ham
