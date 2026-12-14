# Hamiltonian sampling and slow modes in a chiral spin liquid

**The extra global proposal matters more than switching between local kernels.** On the same two frozen 4×4 complex graph SBS fits, weighted exchange nearly matches Hamiltonian movement at 53–55% of its sampling time. But all three local kernels leave the signed staggered magnetization poorly mixed. A separate [global spin-flip experiment](flip.jsonl) changes its split R-hat from 1.30–1.38 to 1.006–1.027. These short probes do not establish equilibration.

[Sampler comparison](mixing.pdf) · [Code](samplers.py) · [Model-specific weights](../../../netketx/operator/ham_chiral_spin_liquid.py)

[Long-chain follow-up](SLOW_MODES.md): 2,048 kept sweeps per chain test whether these improvements extend beyond the sign of a single observable. The [weighted sampler factory](../../../netketx/sampler/spin.py) accepts a graph-independent mapping from pairs to weights; the slot counts belong to the Hamiltonian, not to the sampler.

## Matched snapshots

[Run](samplers.py) from the FeedforwardTNS root with Python 3.14.10, NetKet
3.23.1.dev33+gd9ade7da1 and JAX 0.12.1 (one macOS arm64 CPU device here):

~~~sh
export OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 JAX_PLATFORMS=cpu JAX_ENABLE_X64=1
python -B -m examples.spin_sbs.scaling.samplers
python -B -m examples.spin_sbs.scaling.samplers --global-flip
python -B -m examples.spin_sbs.scaling.figure
~~~

[24 flat records](samplers.jsonl). X = NetKet MetropolisExchange (NN),
H = MetropolisHamiltonian (full training operator), W = MetropolisExchange
with explicit bonds and multiplicity weights, **validation only**.
[Same model and training](csl.py) as the [prior graph run](README.md): open
Glasser Eq. (35), J = Jχ = 1, total Sz = 0, complex128 graph SBS, D = 2,
40 complex SR updates of 128 draws, seed 42. Train once each with X and H.
Compare **within** a training block: all three probes use exactly the same
final variables. Check serialized bytes against the frozen snapshot after
each probe. Both SHA-256 prefixes (`8ef313da6f84b0ca` and `2d603e68c03d85e1`,
respectively) and every existing non-timing field in the 16 original rows
reproduced exactly. After the tensor-network kernels were rewritten (#6) the
same commands give prefixes `da5bff809b7c3888` and `6161855d881cba8a`; all
32 recorded rows here and in [flip.jsonl](flip.jsonl) agree with the new
kernels to within a relative 5e−12, so the records were kept.

Each validation seed (100042–100045) starts 16 fresh chains, discards 32 sweeps
and keeps 64 per chain, 16 proposals per sweep. The four seeds are not four
training replicates. Warm each pairing first at full shape (100041), then
rotate probe order. `sample_s` times synchronized sampling including discard;
`total_s` also includes both local estimators, host readback and spin-sector
check. Neither includes training, probe construction, diagnostics or replay.
Shared CPU timings are approximate.

| Train | Probe | Accept | Move | Kept move | Sample s | Total s | Energy R-hat | Staggered R-hat |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| X | X | .0647 | .0647 | .0599 | .104 | .733 | 1.007–1.014 | 1.321–1.380 |
| X | H | .0876 | .0771 | .0695 | .183 | .814 | 1.003–1.013 | 1.330–1.367 |
| X | W | .0748 | .0748 | .0687 | .101 | .724 | 1.008–1.015 | 1.359–1.371 |
| H | X | .0793 | .0793 | .0716 | .102 | .753 | 1.014–1.043 | 1.302–1.338 |
| H | H | .1019 | .0909 | .0837 | .205 | .858 | 1.011–1.034 | 1.332–1.358 |
| H | W | .0904 | .0904 | .0837 | .108 | .793 | 1.006–1.014 | 1.322–1.373 |

Rates are means, times medians, NetKet split R-hats ranges across seeds.
`acceptance` and `move` cover all 24,576 attempts including discard; `kept_move`
excludes discard. H can accept a self proposal; X and W cannot. To count
changes, replay the native sampler at sweep size 1 from the same initial
sampler state. Check the acceptance count and every retained configuration
against the normal run. Comparing only sweep endpoints would miss reversals.

## Sector mixing and global inversion

`staggered_rhat` uses the signed checkerboard average of ±1 spins. In one
sampling-only extension (X fit, W probe, seed 100042, same 32 discard,
set `probe.chain_length = 1024` before sampling), the first 64 kept sweeps
matched exactly. Only 1/16 chains visited both strictly positive and strictly
negative values in those 64 sweeps; all 16 did over 1,024. Yet R-hat went
from 1.363 to only 1.140 (1.238 over the last 512). Visiting both signs does
not imply equilibration. This single extension is outside the matched table.

A global spin flip stays in the Sz = 0 sector, but Hamiltonian symmetry
does not constrain an unprojected variational fit to have P(−σ) = P(σ).
For every retained draw we computed the absolute log probability ratio
|2 Re[log ψ(−σ) − log ψ(σ)]|. The per-row median (`inversion_median`)
was 1.307 on X and 0.395 on H across all probes: larger/smaller probability
factors of 3.70 and 1.48. The largest observed `inversion_max` was 7.344
and 3.360, respectively. These are sample diagnostics, not sector-wide
bounds. No forced symmetrization: a symmetric global flip proposal would
still need acceptance min(1, P(−σ)/P(σ)), not automatic acceptance.

### A targeted nonlocal proposal

The second command combines NetKet's `GlobalSpinFlipRule` (probability 1/16 at each proposal) and the existing weighted `ExchangeRule` (15/16), via `MultipleRules`. This gives one **attempt** per sweep on average, not one forced flip. The global rule has zero log proposal correction; the Metropolis acceptance still uses the actual probability ratio. Global inversion preserves the chosen total Sz = 0 sector but would violate a fixed nonzero magnetization constraint. It cannot replace local moves.

The eight additional probes use exactly the same two snapshot hashes, seeds, shapes and discards as above. Timings are from a separate warmed pass and should not be used to distinguish small speed differences.

| Train | Move | Sample s | Energy R-hat | Staggered R-hat | Mean real energy/site |
|---|---:|---:|---:|---:|---:|
| X | .0985 | .090 | 1.007–1.016 | 1.006–1.027 | −.486574 |
| H | .1374 | .096 | 1.011–1.024 | 1.011–1.016 | −.490288 |

This targets the sign of one slow mode. The improved diagnostic does not establish convergence of even observables, such as the magnitude of the order parameter. Do not apply a state-dependent single-chain rule to a shared replica move without deriving its joint Hastings factor.

## Estimators and cost

| Train | Probe | Energy/site (Re, Im) | Spin χ/triangle (Re, Im) | E MCSE | E cost | χ MCSE | χ cost |
|---|---|---:|---:|---:|---:|---:|---:|
| X | X | −.485498, +.000117 | −.000151, +.000226 | .003297 | .002834 | .000468 | .000404 |
| X | H | −.488478, +.001648 | −.000618, +.000084 | .002522 | .002277 | .000391 | .000351 |
| X | W | −.486206, +.000529 | −.000339, −.000146 | .002933 | .002553 | .000552 | .000480 |
| H | X | −.492571, +.000472 | +.000162, +.000015 | .003384 | .002969 | .000449 | .000398 |
| H | H | −.489796, −.000851 | +.000041, −.000176 | .003331 | .003152 | .000328 | .000310 |
| H | W | −.491250, −.001265 | −.000318, −.000386 | .002646 | .002335 | .000471 | .000423 |

Complex estimates are seed means. Both observables use the same draws; χ is
the oriented Pauli sum divided by 8 × 36. Imaginary means should vanish in
expectation. `energy` and `chi` are real parts, `_imag` imaginary; append `_se`
to either for MCSE (sample SD of 16 chain means / 4). `_rhat` is for the
real part. Table MCSE = RMS of per-seed real MCSE, **not** error of the
four-seed mean. Cost = RMS of `se * sqrt(total_s)`, lower nominally better.

W had the lowest nominal energy cost on the H fit, but H did on the X fit.
On X the across-seed energy SD was .00311 (X), .00352 (H), .00604 (W).
H had the lowest nominal χ cost on both. Short-chain errors do not cover
equilibration bias. These probes cannot rank optimizers, establish convergence
or resolve tiny chiralities.

## Why weighted exchange matches the conditional proposal

The CPU operator here is LocalOperatorJax. NetKet's
[HamiltonianRuleJax](https://github.com/netket/netket/blob/d9ade7da1/netket/sampler/rules/hamiltonian.py)
samples uniformly among nonzero **slots** in a padded row, not distinct
neighbors or magnitudes. A nonzero diagonal adds one self slot. Different
terms can give the same neighbor, even if their matrix elements sum to zero.

For this spin-½ representation at J = Jχ = 1, every unlike pair has one
swap slot per NN interaction and one per triangle containing that edge.
Each triangle contributes to all three edge weights before masking.
The 42 sorted unique bonds comprise 12 boundary NN (weight 3), 12 interior
NN (5) and 18 plaquette diagonals (2). We pass these relative float weights
to native [ExchangeRule](https://github.com/netket/netket/blob/d9ade7da1/netket/sampler/rules/exchange.py)
via MetropolisExchange. NetKet excludes equal spins; no custom rule.

For a swap x → y of weight w, let M(x) sum the weights of unlike bonds and
N(x) count all populated slots. Then q_H(y|x) = w/N(x) and
q_W(y|x) = w/M(x) = q_H(y|x, non-self). The reverse has the same w, so W
adds log M(x) − log M(y) to the target log ratio; H uses N instead.
This equality is for **proposals**, not accepted transitions. Dropping self
slots without changing the Hastings correction would generally be wrong.
At Sz = 0 there is always an unlike NN bond. Replay checks finite initial
and visited log weights, not the absence of nodes elsewhere.

### Independent native-rule spot checks

On 16 random sector states (JAX key 42), H had 1,087 populated slots,
1,076 non-self. With 4,096 native transitions per state (split key 43):

- W: zero self proposals. Frequencies matched the conditional slot counts
  within 2.92 marginal binomial SD. On all 65,536 draws the native log
  correction agreed with log[reverse/forward] from non-self slot counts
  to < 1e−15 absolute. Verified multiplicities on all 365 distinct start
  and proposed states, not by enumerating the Hilbert space.
- Earlier H check: within 2.79 marginal binomial SD and floating-point
  precision on log corrections; 683 self proposals and 9,182 with zero
  summed matrix element. These are not validation-chain rates.

This equivalence depends on how the operator is stored. In an earlier
separate Numba callback check with sharding disabled, a zero diagonal slot
was retained on five of these states. No Numba or GPU timings are included.
