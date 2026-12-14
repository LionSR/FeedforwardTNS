# Spin backflow SBS

See also [6×6 Ising and complex 4×4 square chiral spin liquid](scaling/README.md) for additional fixed-budget benchmarks.

Open [SpinSBS.ipynb](SpinSBS.ipynb) for two live VMC calculations and a plot of the [recorded CPU study](results.jsonl). Run the following from the repository root, not the notebook directory. The current target is **Python 3.14**, [NetKet 3.24 development](https://github.com/netket/netket/commit/d9ade7da1a38e628ecd6ad3f8f0d40683030cf3e), JAX/jaxlib 0.12.1 and Flax 0.12.12. The Git build reports 3.23.1.dev33+gd9ade7da1. The archived 39 comparison records retain their original NetKet 3.23.0 metadata.

~~~sh
uv venv --python 3.14
source .venv/bin/activate
uv pip install -e '.[test,notebook]'
python -m pytest -q tests
python -m examples.spin_sbs                         # Ground state
python -m examples.spin_sbs --beta-r 0.4            # Rényi-2
python -m examples.spin_sbs --steps 3 --benchmark 3 # Timing only
~~~

Use the same environment as your notebook kernel. The CLI writes one JSON record per run to stdout. No output files are created unless redirected. The notebook and CLI both call [experiment](study.py), which uses [one driver factory](ising.py) for training and timing. For interactive use:

~~~python
from examples.spin_sbs import experiment

result = experiment(L=3, encoder="graph", beta_r=0.4, steps=60)
print(result["energy"])   # Energy per spin and its chain-based standard error
~~~

## What the state represents

[BackflowSBS](../../netketx/models/backflow.py) returns log amplitudes for ground states. With a Kraus dimension it returns $\log \tilde\rho(s,s')$ on the concatenated configurations $(s,s')$, where $\tilde\rho=\Psi\Psi^\dagger$. Each string visit has an independent ancillary index. The encoder sees a single physical configuration, never the ancillas or the other replica. This makes $\tilde\rho$ positive semidefinite by construction. The physical density operator is $\rho=\tilde\rho/\operatorname{tr}\tilde\rho$; sampler ratios and normalized expectations need no explicit trace.

- **Encoder**: bare tensors, a global MLP, or graph message passing. Compute one correction per site and reuse it across visits.
- **Geometry**: [strings](../../netketx/models/strings.py) generates lines, diagonals, plaquettes and snakes. The example uses an open square lattice and virtual traces for plaquette loops. The model accepts arbitrary tuples of site paths. Strings of the same length are batched.
- **Initialization**: thermal runs use two Kraus states and ancillary overlap 0.6. With m visits to a site the noise-free one-flip ratio is the overlap raised to m. Setting --initial-overlap 0 tests a nearly diagonal start. Avoid exactly zero kernel entries when using log derivatives.

## Optimization

The Hamiltonian uses Pauli spins with nearest-neighbor coupling −1 and transverse field 3. Ground-state VMC uses NetKet VMC_SR with the on-the-fly NTK. Use --sgd for plain SGD instead of SR in either mode.

Thermal VMC minimizes βR E + ln tr(ρ²). The [samplers](../../netketx/sampler/thermal.py) target $P(s)\propto\tilde\rho(s,s)$ and $Q(s,s')\propto |\tilde\rho(s,s')|^2$. Q starts on the diagonal and mixes one-copy and joint proposals. The gradient uses P and Q, but the effective SR metric pairs distinct diagonal chains from P × P, following [Lu, Giudice & Cirac, Appendix A](https://arxiv.org/abs/2401.14243v2).

The [thermal force](../../netketx/vqs/mc_mixed_state/free_energy_grad.py) uses NetKet pullbacks. For each physical sample, only the numerator of the local energy is differentiated. The trace derivative is subtracted once, after averaging. The connected term is reduced inside the pullback instead of storing a gradient for every draw. Set `driver.state.chunk_size_grad = 16` before training to trade speed for smaller working buffers; this does not change the chain count or the number of draws.

[renyi_sr](../../netketx/driver/renyi_sr.py) returns a NetKet SR preconditioner. NetKet constructs the centered real Jacobian X of $\log |\tilde\rho|$ divided by the square root of the pair count, handles PyTrees and solves the smaller system using Cholesky without a pseudoinverse retry. When there are fewer pairs than parameters, the adapter uses the Woodbury identity for a general force g and positive shift ε:

    y = solve(X Xᵀ + ε I, X g)
    update = (g − Xᵀ y) / ε

The optimizer supplies the learning rate and minus sign. The force need not lie in the row space of X. This adapter materializes X, needs an even number of diagonal chains and supports the real Ising case only. Complex mixed-state SR and distributed training are not validated.

Both Ising SR paths use NetKet's Cholesky solver with a finite positive shift. The ground-state driver flags a nonfinite update in `driver.info`. The paired solver also measures the norm of the **original** shifted system residual, $\|(X^\mathsf{T} X + \epsilon I)u-g\|_2$, after reconstruction. `driver.preconditioner.info` reports `residual`, `relative_residual` (absolute at zero force) and `solver_failed`. It flags a breakdown if the residual is nonfinite or no better than a zero update, except for an exact solve. Passing this check does **not** certify good conditioning or accuracy.

The Ising factory attaches a NetKet callback that checks the scalar flag before each parameter update. This introduces a synchronization, not a transfer of the kernel or Jacobian. A failed solve raises before the optimizer runs. Callers using `renyi_sr` directly should inspect `info`. There is no implicit choice of a second algorithm or a different shift.

## Native diagnostics and scaling

~~~sh
python -m examples.spin_sbs --diagnostics --auto-chunk
python -m examples.spin_sbs --beta-r 0.4 --diagnostics --log-prefix thermal
~~~

These options use [NetKet’s MCMC, callback and observable tools](https://www.netket.org/posts/07-netket322/). Diagnostics run **after** fixed-budget validation on a probe, not on training chains. They report the initial warm-up and long-chain R-hat separately. Read the recommended sweep size on stderr: NetKet can change its sampling interval during the check. A single monitored channel cannot certify convergence.

- Ground state: warm up and check Z at site 0. Independently estimate the energy to an absolute tolerance of 0.005 per site, with an iteration cap and a flag for whether it was met. V-score and total energy variance use NetKet’s covariance-aware nonlinear estimators. AutoChunkSize is opt-in. To compare to an even-parity projection of a trained state, use the example below. Do not select one parity sector for a full thermal ensemble.
- Thermal state: monitor Z on the physical diagonal P and the product Z₀ Z′₀ on the doubled Q chain. Q is sampled with a plain MCState on the doubled Hilbert space, **not** by evaluating the physical Hamiltonian in the diagonal MCState. Physical off-diagonal terms require $\tilde\rho(s',s)/\tilde\rho(s,s)$. A pure-state subsystem Rényi entropy is not the thermal purity gradient. The thermal driver has a separate gradient chunk size; the ground-state auto-tuner does not tune it.
- The time series counts seconds from the first logged update. Optional JsonLog append mode stores step metrics, including both acceptance rates for mixed states. Use a distinct prefix per independent run. Appending a log does not restore parameters or sampler state. GPU solvers, MLflow and scheduler-specific callbacks are optional upstream facilities, not required by the CPU example.

~~~python
import netket as nk

# state is the converged ground-state MCState, H the Ising operator.
representation = nk.symmetry.spin_flip_representation(state.hilbert)
even = representation.project(state, label="+1")
print(even.expect(H))
~~~

The optional thermal measurement `state.entropy()` returns Rényi entropy $S_2$ in nats and purity $\mathcal P$. For the log kernel it pairs independent halves of the diagonal chains, evaluating $|\tilde\rho(s,t)|^2/[\tilde\rho(s,s)\tilde\rho(t,t)]$ once per pair. Its cost is linear rather than quadratic in retained draws. This changes the finite-sample estimator and can increase variance. NetKet applies the delta method to the chain means for $-\ln\mathcal P$. Use at least four diagonal chains, even in number. This estimate is unreliable if rare overlaps dominate, especially near the identity. It is not part of the free-energy gradient.

## Reproduce the study

~~~sh
python -m examples.spin_sbs --encoder bare mlp graph --seed 42 43 44
python -m examples.spin_sbs --encoder graph bare mlp --seed 42 43 44 --beta-r 0.4
python -m examples.spin_sbs --encoder graph bare mlp --seed 42 43 44 --beta-r 0.4 --initial-overlap 0
python -m examples.spin_sbs --L 4 --encoder bare graph --seed 42 43 44
python -m examples.spin_sbs --L 4 --encoder bare graph --seed 42 43 44 --beta-r 0.4
~~~

Each record includes pre-update training energies and frozen-state validation on fresh chains (2,048 draws, 16 chains, 32 discarded sweeps per chain). The reported error within a run is the standard error of independent chain means; the notebook table reports the sample standard deviation over training seeds. At this budget graph backflow reduced the ground-state energy and variance relative to bare strings. The runs do not establish thermal convergence: energy alone does not rank Rényi free energies. Inspect the off-diagonal fraction as well as acceptance.

[Timing](timing.py) measures synchronized update blocks after a first update and a warm-up block. Raw draws/s are not effective samples/s. Compare at matched wall time before scaling. The legacy raw-amplitude examples and cluster scripts are not part of this benchmark.
