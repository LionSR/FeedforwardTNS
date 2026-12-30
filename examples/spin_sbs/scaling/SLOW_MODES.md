# What global spin flips change in the 4×4 CSL benchmark

**Use 1/16 as a starting point for these two frozen fits.** It removes most
of the measured sign persistence without spending a quarter of the proposals
on moves that leave $|m|$, $m^2$ and spin-pair products unchanged. Increasing the
fraction to 1/4 further reduces signed lag-one autocorrelation but slows the
even observables. This is a fixed-budget comparison, not a proof of equilibrium
or a universal optimum.

## Use the same proposal on another lattice

~~~python
from netketx.sampler import weighted_spin_exchange

sampler = weighted_spin_exchange(hi, weights, flip_probability=1 / hi.size, n_chains=16)
~~~

Here `hi` is a spin Hilbert space at zero magnetization. `weights` maps each undirected pair to its positive relative proposal weight. Use a connected graph. NetKet masks inactive exchanges and computes the Hastings correction. This is a single-copy kernel, not a proposal for a pair of thermal replicas. No flip is automatically accepted. The probability 1/16 is specific to the 16-site study; one attempted flip per sweep on larger systems is a proposal to test, not a scaling law.

## What is compared

[Code](slow_modes.py) · [32 records](slow_modes.jsonl) · [64-sweep baseline](SAMPLERS.md).

We reuse the two frozen complex graph-SBS fits of the open 4×4 CSL
($J=J_\chi=1$, $S^z=0$). X was trained by nearest-neighbor exchange, H by Hamiltonian sampling
(seed 42, $D=2$, 40 SR updates of 128 samples). Compare **within** a fit. The
probes use NetKet's Hamiltonian sampler (H), multiplicity-weighted exchange
(W), or `MultipleRules` choosing W or `GlobalSpinFlipRule` independently per proposal.
F16 (`flip16`) chooses inversion with $p=1/16$, F4 (`flip4`) with $p=1/4$.
These are one and four **attempts** per sweep in expectation. Both keep
native Metropolis–Hastings, including W's proposal correction. Inversion
preserves this sector. Its proposal is symmetric but its acceptance is
$\min(1,P(-s)/P(s))$ with $P=|\psi|^2$. No spin projection or automatic flip.

Each probe has four fresh seeds (100042–100045), each with 16 chains, 32 discarded
then 2,048 kept sweeps per chain, 16 proposals per sweep. The 524,288
post-discard proposals per row give 32,768 correlated draws. Seeds repeat
across probes, so comparisons can be correlated. They do not replicate training.

## Signed staggered magnetization

Counts are means per chain over 2,048 kept sweeps. Signs skip $m=0$; cores
require alternating between $m\ge 1/2$ and $m\le -1/2$. Magnitude counts
passages between $|m|=1$ and $|m|\le 1/2$. Autocorrelations are seed means;
R-hat ranges are across seeds, tail max uses the final 1,024 sweeps only.

| Fit | Probe | Signs | Cores (min–max) | Magnitude | ρ(m): 1, 16, 128 | R-hat(m) | Tail max |
|---|---|---:|---:|---:|---:|---:|---:|
| X | W | 9.0 | 7.4 (2–15) | 153.6 | 0.972, 0.848, 0.353 | 1.0927–1.1149 | 1.1884 |
| X | H | 8.3 | 6.8 (0–14) | 150.9 | 0.969, 0.828, 0.297 | 1.0500–1.1248 | 1.1808 |
| X | F16 | 501.8 | 497.0 (441–543) | 149.7 | 0.269, 0.001, 0.003 | 1.0003–1.0006 | 1.0013 |
| X | F4 | 677.6 | 670.5 (596–736) | 129.9 | 0.023, -0.004, 0.001 | 1.0000–1.0003 | 1.0008 |
| H | W | 18.6 | 15.0 (8–28) | 207.7 | 0.970, 0.777, 0.177 | 1.0487–1.0698 | 1.1248 |
| H | H | 19.6 | 15.5 (8–26) | 206.1 | 0.969, 0.770, 0.133 | 1.0401–1.0688 | 1.1331 |
| H | F16 | 799.1 | 786.7 (736–839) | 201.5 | 0.177, 0.004, 0.002 | 1.0002–1.0006 | 1.0011 |
| H | F4 | 971.5 | 954.8 (910–999) | 174.3 | 0.005, -0.001, -0.002 | 1.0001–1.0004 | 1.0012 |

**Every** W and H chain visited both signs. Yet on X the signed lag-128
correlations were 0.353 and 0.297, and one H chain never crossed between
the two cores. The X/W seed 100042 trajectory also reproduces the short
study: 1/16 chains saw both signs in 64 sweeps and 16/16 in 1,024, while
R-hat was still 1.140 at 1,024 and 1.101 at 2,048.

### Does the sign distribution match the fitted weights?

The observed positive fraction should **not** be forced to 1/2. The residual
compares $m$ to its conditional expectation on the sampled inversion pair
(derivation below). Drift is late minus early mean; span is max minus min
of four seed means. Errors use 64 chain means. The last column multiplies
that SE by the square root of **summed sampling seconds** across the four
seeds; lower is nominally better at fixed cost.

| Fit | Probe | P(m>0) | m | Residual | Drift(m) | Seed span(m) | SE(m)√s |
|---|---|---:|---:|---:|---:|---:|---:|
| X | W | 0.242 | -0.4494 ± 0.0273 | 0.0475 ± 0.0269 | 0.0545 | 0.0975 | 0.1110 |
| X | H | 0.210 | -0.5050 ± 0.0308 | -0.0068 ± 0.0303 | -0.1048 | 0.1356 | 0.1825 |
| X | F16 | 0.214 | -0.4985 ± 0.0023 | 0.0000 ± 0.0022 | -0.0028 | 0.0083 | 0.0099 |
| X | F4 | 0.215 | -0.4976 ± 0.0020 | 0.0007 ± 0.0018 | 0.0000 | 0.0048 | 0.0081 |
| H | W | 0.593 | 0.1600 ± 0.0277 | -0.0082 ± 0.0273 | 0.0503 | 0.2325 | 0.1033 |
| H | H | 0.608 | 0.1858 ± 0.0230 | 0.0177 ± 0.0228 | 0.0386 | 0.1725 | 0.1315 |
| H | F16 | 0.598 | 0.1689 ± 0.0027 | 0.0009 ± 0.0027 | 0.0060 | 0.0069 | 0.0107 |
| H | F4 | 0.599 | 0.1690 ± 0.0024 | 0.0010 ± 0.0024 | -0.0020 | 0.0039 | 0.0098 |

F16 reduced the signed SE by about a factor of 12 on X and 10 on H relative
to W. On H, W's pooled residual looks small, but individual seed means of
$m$ span 0.0331 to 0.2656. The four F16 means lie between 0.1649 and 0.1718.
Pooling alone can hide that instability.

## Even observables

Nearest-neighbor (NN) and opposite-corner (Far) spin products are averaged
over all such pairs. The last column is the largest full-run R-hat across
four observables and four seeds.

| Fit | Probe | abs(m) | m² | NN | Far | Lag one, same order | Max R-hat |
|---|---|---:|---:|---:|---:|---:|---:|
| X | W | 0.8693 ± 0.0009 | 0.7837 ± 0.0014 | -0.8360 ± 0.0011 | 0.7430 ± 0.0025 | 0.459, 0.450, 0.403, 0.441 | 1.0021 |
| X | H | 0.8706 ± 0.0008 | 0.7853 ± 0.0011 | -0.8368 ± 0.0009 | 0.7474 ± 0.0023 | 0.450, 0.443, 0.398, 0.442 | 1.0023 |
| X | F16 | 0.8697 ± 0.0007 | 0.7844 ± 0.0011 | -0.8362 ± 0.0008 | 0.7461 ± 0.0020 | 0.474, 0.465, 0.417, 0.463 | 1.0015 |
| X | F4 | 0.8696 ± 0.0009 | 0.7843 ± 0.0014 | -0.8359 ± 0.0011 | 0.7467 ± 0.0023 | 0.550, 0.544, 0.497, 0.536 | 1.0026 |
| H | W | 0.8380 ± 0.0008 | 0.7369 ± 0.0012 | -0.7983 ± 0.0010 | 0.6748 ± 0.0022 | 0.466, 0.460, 0.425, 0.437 | 1.0014 |
| H | H | 0.8378 ± 0.0008 | 0.7368 ± 0.0011 | -0.7979 ± 0.0009 | 0.6755 ± 0.0024 | 0.469, 0.461, 0.429, 0.438 | 1.0015 |
| H | F16 | 0.8370 ± 0.0008 | 0.7356 ± 0.0012 | -0.7974 ± 0.0010 | 0.6719 ± 0.0022 | 0.485, 0.479, 0.446, 0.455 | 1.0022 |
| H | F4 | 0.8358 ± 0.0010 | 0.7340 ± 0.0014 | -0.7956 ± 0.0012 | 0.6717 ± 0.0027 | 0.565, 0.559, 0.525, 0.529 | 1.0021 |

For **all eight matched fit–seed pairs**, F4 versus F16 gave more sign
and core passages, fewer magnitude passages and **higher** lag-one correlation
for each of the four even observables. It trades a mean of 15 local attempts
per sweep for 12. The effect is short-range in these traces: absolute even
correlations at lags 16 and 128 were below 0.021 in every run. Compare equal
proposal counts, not equal elapsed time: F4/F16 sampling-time ratios varied
from 0.81 to 1.50 on the shared CPU.

## Energy and chirality on the same samples

Times are seconds per seed, averaged over four seeds. Energy is per site;
chirality is per triangle. The imaginary parts have zero target mean for
these Hermitian operators.

| Fit | Probe | Sample s | Total s | Re E | 10³ Re χ | 10³ Im E | 10³ Im χ |
|---|---|---:|---:|---:|---:|---:|---:|
| X | W | 4.13 | 40.31 | -0.48622 ± 0.00027 | -0.357 ± 0.044 | 0.326 ± 0.248 | 0.029 ± 0.048 |
| X | H | 8.80 | 46.54 | -0.48641 ± 0.00026 | -0.341 ± 0.047 | -0.055 ± 0.212 | -0.029 ± 0.047 |
| X | F16 | 4.45 | 42.84 | -0.48674 ± 0.00025 | -0.434 ± 0.044 | 0.056 ± 0.224 | -0.057 ± 0.045 |
| X | F4 | 4.34 | 41.95 | -0.48641 ± 0.00031 | -0.302 ± 0.044 | -0.080 ± 0.240 | -0.083 ± 0.042 |
| H | W | 3.49 | 33.60 | -0.48856 ± 0.00027 | 0.075 ± 0.033 | -0.229 ± 0.282 | -0.113 ± 0.055 |
| H | H | 8.16 | 43.44 | -0.48879 ± 0.00029 | -0.024 ± 0.041 | -0.216 ± 0.235 | 0.022 ± 0.044 |
| H | F16 | 3.81 | 35.49 | -0.48844 ± 0.00030 | -0.011 ± 0.039 | -0.226 ± 0.222 | -0.013 ± 0.044 |
| H | F4 | 4.33 | 41.44 | -0.48820 ± 0.00028 | 0.014 ± 0.041 | 0.082 ± 0.258 | -0.023 ± 0.044 |

The real energy and χ R-hats were all below 1.0009, even where signed
$m$ mixed poorly. The gains in signed precision did **not** translate to
consistent gains in either estimator. For example, on X the energy SE was
0.00025 for F16 versus 0.00027 for W, while on H it was 0.00030 versus
0.00027. On H, W's imaginary χ was about two SE from zero. Treat these as
checks on frozen fits, not ground-state estimates or a ranking of optimizers.

## Reading the diagnostics

- $m=\sum_{xy}(-1)^{x+y}s_{xy}/16$, with $s=\pm1$. `positive` and `zero` are
  the fractions at $m>0$ and $m=0$. Per-chain counts are passages at **sweep
  endpoints**, not accepted moves. `sign_switches`, `core_switches` and
  `magnitude_switches` skip intermediate values. The first visit does not
  count; a round trip counts twice.
- `abs_m` and `m2` are $|m|$ and $m^2$. `nn` and `far` average $s_i s_j$
  over the 24 nearest-neighbor bonds and two opposite-corner pairs respectively,
  not connected correlators. `energy` is per site and `chi` is oriented spin
  chirality per triangle (Pauli sum divided by $8\times36$); `_imag` records the
  imaginary component. Both use every kept draw.
- `rhat` is NetKet split R-hat on **one seed**; `tail_rhat` uses just its last
  1,024 sweeps, `drift` is second-half minus first-half mean. `rho` at lags
  $k=1,16,128$ averages $(x_t-\bar x)(x_{t+k}-\bar x)$ over all within-chain
  pairs, divided by the pooled variance. Centering at the seed mean retains
  differences between chains. These finite-run diagnostics are not ESS estimates.
- Each `se` is the sample SD of 16 chain means divided by 4. Tables use means
  ± Monte Carlo SE across all 64 chain means per cell. For the four row means
  $a_i$ and errors $e_i$, the pooled squared SE is
  $[15\sum_i e_i^2 + \sum_i(a_i-\bar a)^2]/(4\times63)$.
  This measures run-to-run uncertainty, **not** initialization bias.

A separate balance check needs no preferred sign. Conditional on the unordered
pair $\lbrace s,-s\rbrace$, the target mean of $m$ is

$$
 m(s)\frac{P(s)-P(-s)}{P(s)+P(-s)} = m(s)\tanh\left(\Re[\log\psi(s)-\log\psi(-s)]\right).
$$

`residual` is observed $m$ minus that conditional mean, computed per draw
before estimating its error. Its target expectation is zero even for an
asymmetric fit. Passing this check does not verify how often each pair is visited.

## Reproduction and checks

From the FeedforwardTNS root with Python 3.14.10, NetKet
3.23.1.dev33+gd9ade7da1, JAX 0.12.1, one macOS arm64 CPU device:

~~~sh
export OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 JAX_PLATFORMS=cpu JAX_ENABLE_X64=1
python -B -m examples.spin_sbs.scaling.slow_modes > /tmp/slow_modes.jsonl
~~~

Warm each kernel on seed 100041 and rotate order across recorded seeds.
`sample_s` sums synchronized sampling times including discard. `total_s` adds
both local estimators, host readback and sector check; neither includes training,
warmup, diagnostics or file output. `acceptance` includes discard and can include
Hamiltonian self moves. Timings on a shared laptop are approximate.

Each `MCState.sample` continues the same chains and RNG with `reset_chains=False`,
resetting counters but discarding only on the first call. Use 32 fixed blocks
of 64 sweeps and `MCState.chunk_size=1024`, above the padded connectivities
97 (H) and 72 (χ). NetKet chunks before building connected rows (10 and 14
source configurations per group). Concatenate only scalar traces, not connected
states. In a W pilot (X, 100042) JAX logged no new compilations on the
three continuation calls.

The recorded runs were batched by fit and seed pairs (100042–43, 100044–45)
using `compare(fit=..., seeds=...)` with the same warmup and order as the command
above. We checked serialized variables for changes after each run. Both batches
per fit reproduced the original SHA-256 prefixes: `8ef313da6f84b0ca` (X) and
`2d603e68c03d85e1` (H). Timing is not part of reproducibility. The rewritten
tensor-network kernels (#6) change the final variables in their last bits
(prefixes `da5bff809b7c3888` and `6161855d881cba8a`); the four X rows at seed
100042 recomputed with them agree with the records to within 1e−12.

For validation we temporarily retained the raw paths outside the project.
Recomputing the first 64 sweeps of the 24 overlapping records reproduced
signed R-hat, complex energy and χ means and errors, and both real R-hats
within $3\times10^{-16}$ absolute. We independently checked the switch counts,
both spatial averages, lag correlations and pooled errors directly from
the 64 chains in each cell. On X, seed 100042, a single 2,048-sweep sampling
call for each of the four kernels reproduced every kept spin and acceptance
rate exactly. Directly normalizing the two inversion probabilities gave the
same residual within $3\times10^{-16}$ on those paths. The four recorded
batches took about 24 minutes total; peak RSS stayed below 1 GiB per batch
(macOS `/usr/bin/time -l`).
