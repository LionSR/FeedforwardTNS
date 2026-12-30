# String-bond states with neural backflow

This example compares string-bond states with and without neural backflow on the transverse-field Ising model (coupling $J=-1$, field $h=3$) on small open squares. Ground states and thermal states are both compared with exact results. [SpinSBS.ipynb](SpinSBS.ipynb) computes one state of each kind in a few minutes and draws the results below. Larger lattices and the chiral spin liquid are in [scaling](scaling/README.md).

## The states

A string-bond state multiplies the amplitudes of several matrix product states. Each of them runs along one string of sites, here one string per row and one per column, and has its own matrices of size $D\times D$.

With backflow these matrices also depend on the other spins. An encoder reads the whole configuration $s$ and returns four numbers per site, and a trained linear map turns them into a correction, which is added to every matrix at this site. The encoder `dense` is a network with one hidden layer. The encoder `graph` exchanges messages between neighbouring sites twice. `none` is the string-bond state without backflow.

A density operator is $\rho\propto\Psi\Psi^\dagger$, where each matrix of the string-bond state $\Psi$ has one more index with two values, over which the product sums. This makes $\rho$ positive by construction. The encoder reads only the spins and not these additional indices, so the sum over them can be done along each string.

The models are [`BackflowSBS`](../../netketx/models/backflow.py) for pure states and `BackflowSBDO` for density operators in the [experiment layer](../../netketx/experiment/ansatz.py). They take other sets of [strings](../../netketx/models/strings.py) as well, such as diagonals, plaquettes and snakes.

## Optimization

Ground states minimize the energy with stochastic reconfiguration (SR), solved in the space of the samples (MinSR).

Thermal states minimize $\beta E-S_2$ at $\beta=0.4$, with the energy $E=\mathrm{tr}(\rho H)$ and the Rényi-2 entropy $S_2=-\ln\mathrm{tr}\rho^2$. The minimum over all density operators is $\rho\propto\max(\mu-H,0)$, where $\mu$ follows from $\beta$. This state is called the Rényi-2 ensemble and differs from the Gibbs state at the same $\beta$. A lower energy alone does not make a thermal state better, because the entropy counts as well.

The gradient needs [two sets of samples](../../netketx/sampler/thermal.py): configurations $s$ with probability $\propto\rho(s,s)$ and pairs $(s,s')$ with probability $\propto|\rho(s,s')|^2$. The metric of SR takes its pairs from independent chains of the first kind ([Lu, Giudice and Cirac, Appendix A](https://arxiv.org/abs/2401.14243v2)). It exists for real parameters only.

At the start of a thermal run every matrix is close to a multiple of the identity. For each spin direction the multiples form a vector over the additional index, and `initial_overlap=0.6` sets the overlap of the two vectors. A flipped spin then reduces $\rho(s,s')$ by a factor of 0.6 for each string through the site. With overlap 0 these elements almost vanish and the derivatives of $\ln\rho(s,s')$ are very large, so SR makes only small steps: on 3 × 3 sites with the encoder `graph`, 200 updates then lower $\beta E-S_2$ per site only to −0.75 instead of −1.27.

## Results

[results.csv](results.csv) holds one row per run of the second command below: four models on two lattices, each from three random starts, after 1,000 updates with 512 samples (rate 0.02, shift 0.05). Every state is measured with 32,768 new samples. The table shows how far the minimized quantity lies above its exact minimum, in $10^{-3}$ per site: the mean and the standard deviation over the three starts, and in parentheses the statistical error of the mean. The two numbers of parameters belong to the pure state and to the density operator.

| Model | Parameters, 4 × 4 | Energy, 3 × 3 | Energy, 4 × 4 | Free energy, 3 × 3 | Free energy, 4 × 4 |
|---|---:|---:|---:|---:|---:|
| no backflow, $D=2$ | 256 / 512 | 3.59 ± 1.02 (0.22) | 3.81 ± 0.43 (0.17) | 32.55 ± 1.46 (0.26) | 44.13 ± 1.13 (0.19) |
| no backflow, $D=4$ | 1,024 / 2,048 | 2.41 ± 0.18 (0.19) | 3.52 ± 0.24 (0.18) | 31.32 ± 0.91 (0.25) | 41.79 ± 0.03 (0.20) |
| dense encoder, $D=2$ | 1,648 / 1,936 | 0.01 ± 0.09 (0.04) | 0.09 ± 0.03 (0.03) | 22.82 ± 5.63 (0.32) | 28.42 ± 1.69 (0.19) |
| graph encoder, $D=2$ | 336 / 624 | −0.01 ± 0.01 (0.01) | 0.04 ± 0.01 (0.02) | 21.94 ± 5.31 (0.31) | 31.04 ± 0.55 (0.15) |

**Ground states.** Without backflow the energy stays 2 to 4 × 10⁻³ above the exact one, and a larger $D$ changes little. With backflow the error falls to 0.1 × 10⁻³ or less, which on 3 × 3 sites is not visible within the statistical error. On 4 × 4 sites the encoder `graph` does this with a third of the parameters of the state with $D=4$.

**Thermal states** are much less accurate. Backflow lowers the excess by about a third and $D=4$ by about 5%. On 3 × 3 sites the three starts differ more from each other than the two encoders do. All states are too pure: their entropy $S_2$ per site lies between 0.09 and 0.18, while the exact value is 0.224 on 3 × 3 and 0.222 on 4 × 4 sites. Their energies were still changing after 1,000 updates, so the table compares the models after the same number of updates and does not show the best that each of them can reach.

**Run time.** On 4 × 4 sites and four CPU threads, 1,000 updates of the density operator took 9 minutes without backflow at $D=2$, 21 minutes at $D=4$, 14 minutes with the encoder `dense` and 19 minutes with `graph`. For the pure states it was 2, 4, 4 and 5 minutes. The states with backflow are therefore better than the state with $D=4$ at a similar run time.

## Running it

~~~sh
python -m examples.spin_sbs                                          # 3 × 3 with 400 updates
python -m examples.spin_sbs --L 3 4 --steps 1000 --save results.csv  # the table above
~~~

Both commands run from the root of the repository in the environment of the [main README](../../README.md#installation). A finished run is stored in `runs/` and is not repeated. From Python, `study` returns the rows as a pandas DataFrame:

~~~python
from examples.spin_sbs import study

rows = study(beta=0.4, L=3, seeds=(42,), steps=400)
~~~
