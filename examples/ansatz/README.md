# Every ansatz family

[compare.py](compare.py) trains each family of the [experiment catalogue](../../netketx/experiment/ansatz.py) at its smallest size on the transverse-field Ising model (J = −1, h = 3) on an open 4 × 4 square, evaluates it with 2,048 new samples, and prints the results in order together with the exact value. Run from the repository root:

~~~sh
python -m examples.ansatz                         # ground states: energy
python -m examples.ansatz --beta 0.4 --steps 200  # thermal states: free energy βE − S₂
~~~

Thermal states minimize $\beta E-S_2$ with the Rényi-2 entropy $S_2=-\ln\mathrm{tr}\rho^2$. The exact value is the minimum over all density operators, which belongs to $\rho\propto\max(\mu-H,0)$ and not to the Gibbs state. All families use stochastic reconfiguration with the same rate and shift. The default budget is 100 updates with 512 samples from 16 chains, which shows that every family trains, but not which one is best after convergence.

From Python, `compare` returns the `netketx.experiment.table` of its runs, a pandas DataFrame, with two more columns: the number of parameters and the statistical error of the minimized quantity. It also takes a list of ansätze of any size, other side lengths `L` and several seeds:

~~~python
from examples.ansatz import compare, exact
from netketx import experiment as x

rows = compare(
    beta=0.4, ansaetze=[x.MPDO(bond_dim=2), x.MPDO(bond_dim=4)], L=3, seeds=(0, 1)
)
print(rows["FreeEnergy"] - exact(L=3, beta=0.4))
~~~

Runs land in `runs/`, so a second call reuses finished runs and a larger `steps` continues them. A family that is added to the catalogue joins `PURE` or `MIXED` here and the per-family test in [tests/test_experiment.py](../../tests/test_experiment.py). The [comparison of string-bond states with and without backflow](../spin_sbs/README.md) uses the same functions.
