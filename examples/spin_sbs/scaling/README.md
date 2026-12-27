# Fixed-budget spin SBS on CPU

See also [four native sampler choices on identical frozen states](SAMPLERS.md) and [long-chain tests of signed and even observables](SLOW_MODES.md).

Run from the repository root in the [environment of the main README](../../../README.md#installation).
The [six records](results.jsonl) use Python 3.14.10, NetKet 3.23.1.dev33+gd9ade7da1 and
JAX 0.12.1 on one CPU device. The first two commands need the
[earlier version of the Ising example](https://github.com/LionSR/FeedforwardTNS/tree/7b44b735978e2f9ffcb34386324c6a891310aa5b/examples/spin_sbs),
which printed JSON.

~~~sh
(
  export OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 JAX_PLATFORMS=cpu JAX_ENABLE_X64=1
  python -B -m examples.spin_sbs --L 6 --encoder graph bare --steps 40 --samples 128 --validation 1024
  python -B -m examples.spin_sbs --L 6 --encoder graph bare --steps 40 --samples 128 --validation 1024 --beta-r 0.4
  python -B -m examples.spin_sbs.scaling.csl
  python -B -m examples.spin_sbs.scaling.csl --graph
)
~~~

All runs use open boundaries, row and column strings, bond dimension 2, SR shift
0.05, seed 42, 16 chains, 5 discarded sweeps per chain and 40 updates of 128
draws (per distribution). **Validation** freezes the final parameters and starts
16 fresh chains with seed 100042, discarding 32 sweeps per chain and keeping
64 draws each. Errors are standard errors of chain means, not variation across
training seeds. Energies are per site; training endpoints in the records are
pre-update. Budgets match updates and draws, not runtime.

## 6×6 Ising

Pauli coupling −1 and field 3. Ground runs use real NetKet VMC_SR (learning
rate 0.02). Rényi-2 runs use βR = 0.4, Kraus dimension 2, initial overlap 0.6
and learning rate 0.002. The force uses P and Q. The real SR metric uses
independent pairs from P. Acceptance is for the physical chain, then Q where applicable.

| Target | Encoder | Parameters | Validation energy ± SE | Energy R-hat | Acceptance |
|---|---|---:|---:|---:|---:|
| Ground | graph | 656 | −3.15419 ± 0.00036 | 1.010 | 0.708 |
| Ground | bare | 576 | −3.08838 ± 0.00421 | 1.007 | 0.654 |
| Rényi-2 | graph | 1264 | −2.62633 ± 0.00408 | 1.032 | 0.406 / 0.264 |
| Rényi-2 | bare | 1152 | −1.71830 ± 0.00647 | 1.008 | 0.940 / 0.695 |

Graph ground-state variance per site was 0.00840 versus 0.45757 bare. The
thermal graph R-hat warrants longer chains. Nearly all Q draws were off diagonal
(100% graph, 99.90% bare); that alone does not demonstrate mixing. We measured
energy, not purity or free energy, so these numbers cannot rank thermal objectives.

## 4×4 chiral spin liquid: ground-state smoke only

[csl.py](csl.py) uses [Glasser et al., Eq. (35)](https://arxiv.org/abs/1710.04045),
J = Jχ = 1, all 36 counterclockwise triangles (site = xL + y), and nearest-neighbor
Metropolis exchange at total Sz = 0. NetKet VMC_SR uses complex mode, an explicit
sample-space kernel, Cholesky and learning rate 0.05. Bare remains the default.

The shared [GraphFeatures](../../../netketx/models/backflow.py) uses two width-4
mean-neighbor layers. Set `param_dtype=jnp.complex128` on both the encoder
and SBS: NetKet rejects a mixed real/complex parameter tree in this SR path.
The default real encoder is unchanged. Split tanh applies tanh
to each channel separately: bounded, non-holomorphic, and used with complex SR.
All 336 parameters are complex128 (48 encoder, 32 projection, 256 string tensors).
No complex thermal run was performed.

| Encoder | Validation observable | Real ± SE | Imaginary ± SE |
|---|---|---:|---:|
| bare | Energy per spin | −0.40922 ± 0.00292 | +0.00333 ± 0.00225 |
| graph | Energy per spin | −0.48908 ± 0.00248 | +0.00211 ± 0.00138 |
| bare | Spin chirality per triangle | −0.01216 ± 0.00062 | −0.00009 ± 0.00065 |
| graph | Spin chirality per triangle | −0.00058 ± 0.00047 | +0.00024 ± 0.00042 |

The script checks parameter dtypes, finite training means and deltas, the
validation spin sector and both channels of NetKet's `LocalEstimators.data`.
For graph, the largest absolute changes in imaginary parts from initialization
were 0.39937 (encoder), 0.41433 (projection) and 0.16505 (string tensors).
Imaginary observable means should vanish in expectation.

| Encoder | Energy variance per site | Real-energy R-hat | Acceptance |
|---|---:|---:|---:|
| bare | 0.23241 | 1.014 | 0.292 |
| graph | 0.16587 | 1.014 | 0.064 |

Variance uses the squared modulus of centered local energies. Both runs
reproduced at the same seed. The graph energy estimate was lower, but low
exchange acceptance warrants longer chains and independent seeds. Energy
R-hat alone cannot establish mixing. Neither run establishes ground-state
convergence or topological order.

## Independent spot checks

On 128 initial training draws per case, without enumerating the Hilbert space:

- Direct single-flip ratios plus nearest-neighbor products reproduced both
  6×6 graph Ising local energies to within 3e−14 (total energy).
- For bare CSL, reconstructing the interactions from spin swaps and their commutators
  reproduced complex local energies within 4e−15. Reversing orientation changed
  them by up to 0.344.
- For bare CSL, a complex parameter-space solve with a JAX log-amplitude Jacobian agreed
  with the first NetKet SR direction within 3e−15 per entry. Using only real
  local energies instead changed it by up to 0.0902.
