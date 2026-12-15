# Every ansatz family

[compare.py](compare.py) trains each family of the [experiment catalogue](../../netketx/experiment/ansatz.py) on the open 4 × 4 Ising model (J = −1, h = 3) at its smallest size, evaluates it with 2,048 samples and prints the results in order. Ground states use MinSR, Rényi-2 states the paired Rényi SR with replica moves. Run from the repository root:

~~~sh
python -m examples.ansatz                         # ground states, against exact diagonalization
python -m examples.ansatz --beta 0.4 --steps 200  # Rényi-2 free energies
~~~

From Python, `compare` returns the `netketx.experiment.table` of its runs, a pandas DataFrame:

~~~python
from examples.ansatz import compare

rows = compare(beta=0.4, steps=200)
~~~

Runs land in `runs/`, so a second call reuses finished runs and a larger `steps` continues them. Default budget: 100 updates with 512 samples on 16 chains; it is a smoke comparison, not a converged benchmark. Add a family to the catalogue and it joins `PURE` or `MIXED` here and the per-family test in [tests/test_experiment.py](../../tests/test_experiment.py).
