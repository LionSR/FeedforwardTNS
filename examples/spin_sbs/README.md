# Spin backflow SBS

Open [SpinSBS.ipynb](SpinSBS.ipynb) for two live VMC calculations and a plot of the [recorded CPU study](results.jsonl). Run the following from the repository root, not the notebook directory. Tested on Python 3.12 with NetKet 3.23.0, JAX/jaxlib 0.12.1 and Flax 0.12.12.

~~~sh
uv venv --python 3.12
source .venv/bin/activate
uv pip install -e '.[test,notebook]' netket==3.23.0 jax==0.12.1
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

[BackflowSBS](../../netketx/models/backflow.py) returns log amplitudes for ground states. With a Kraus dimension it returns log R on concatenated configurations (s, s′), where R = Ψ Ψ†. Each string visit has an independent ancillary index. The encoder sees a single physical configuration, never the ancillas or the other replica. This makes R positive semidefinite by construction. The physical density operator is R / tr R; sampler ratios and normalized expectations need no explicit trace.

- **Encoder**: bare tensors, a global MLP, or graph message passing. Compute one correction per site and reuse it across visits.
- **Geometry**: [strings](../../netketx/models/strings.py) generates lines, diagonals, plaquettes and snakes. The example uses an open square lattice and virtual traces for plaquette loops. The model accepts arbitrary tuples of site paths. Strings of the same length are batched.
- **Initialization**: thermal runs use two Kraus states and ancillary overlap 0.6. With m visits to a site the noise-free one-flip ratio is the overlap raised to m. Setting --initial-overlap 0 tests a nearly diagonal start. Avoid exactly zero kernel entries when using log derivatives.

## Optimization

The Hamiltonian uses Pauli spins with nearest-neighbor coupling −1 and transverse field 3. Ground-state VMC uses NetKet VMC_SR with the on-the-fly NTK. Use --sgd for plain SGD instead of SR in either mode.

Thermal VMC minimizes βR E + ln tr(ρ²). The [samplers](../../netketx/sampler/thermal.py) target P(s) proportional to R(s,s) and Q(s,s′) proportional to |R(s,s′)|². Q starts on the diagonal and mixes one-copy and joint proposals. The gradient uses P and Q, but the effective SR metric pairs distinct diagonal chains from P × P, following [Lu, Giudice & Cirac, Appendix A](https://arxiv.org/abs/2401.14243v2).

The [thermal force](../../netketx/vqs/mc_mixed_state/free_energy_grad.py) uses NetKet pullbacks. For each physical sample, only the numerator of the local energy is differentiated. The trace derivative is subtracted once, after averaging. The connected term is reduced inside the pullback instead of storing a gradient for every draw. Set `driver.state.chunk_size_grad = 16` before training to trade speed for smaller working buffers; this does not change the chain count or the number of draws.

[renyi_sr](../../netketx/driver/renyi_sr.py) returns a NetKet SR preconditioner. NetKet constructs the centered real Jacobian X of log |R| divided by the square root of the pair count, handles PyTrees and solves the smaller system using Cholesky with a pseudoinverse fallback. When there are fewer pairs than parameters, the adapter uses the Woodbury identity for a general force g and positive shift ε:

    y = solve(X Xᵀ + ε I, X g)
    update = (g − Xᵀ y) / ε

The optimizer supplies the learning rate and minus sign. The force need not lie in the row space of X. This adapter materializes X, needs an even number of diagonal chains and supports the real Ising case only. Complex mixed-state SR and distributed training are not validated.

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
