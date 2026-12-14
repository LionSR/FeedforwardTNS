# Tensor-network ansätze

[Ansatz.ipynb](Ansatz.ipynb) trains every model family in [netketx.models](../../netketx/models) on the open 4 × 4 Ising model, for the ground state and for the Rényi-2 thermal state. The command line does the same and prints one JSON record per run. Run from the repository root:

~~~sh
python -m examples.ansatz --list
python -m examples.ansatz                                # every pure ansatz
python -m examples.ansatz MPSOpen EPS --size 2 4 --seed 42 43
python -m examples.ansatz --beta-r 0.4                   # every mixed ansatz
python -m examples.ansatz PEPDOOpen DeepEPDO --beta-r 0.4 --steps 200
~~~

From Python:

~~~python
from examples.ansatz import build, experiment

record = experiment("Lines2DSBS", size=4, steps=200)
model = build("EPDO", hilbert, 3, mixed=True)  # any NetKet spin-1/2 Hilbert space
~~~

## Registry

[zoo.py](zoo.py) maps each name to `build(hilbert, size)`. All models run in log mode, so they plug into NetKet's `MCState`, `VMC_SR` and samplers, and into `netketx.vqs.MCMixedState` with the [Rényi samplers](../../netketx/sampler/thermal.py). `size` is the bond dimension, except for EPS/EPDO (plaquette width) and RBM/NDM (hidden-unit density). Mixed models have Kraus dimension 2.

| Kind | Chains and strings | Plaquettes and PEPS | Neural, deep, composite |
|---|---|---|---|
| Pure, log ψ(s) | `MPSOpen`, `MPSPeriodic`, `DiagMPS`, `SnakeSBS`, `Lines2DSBS`, `Lifted2DSBS`, `DiagSBS` | `EPS`, `EPS_shared`, `PEPSOpen` | `RBM`, `DeepEPS`, `EPSxRBM` |
| Mixed, log ρ̃(s, s′) | `MPDOOpen`, `MPDOPeriodic`, `DiagMPDO`, `SnakeSBDO`, `Lines2DSBDO`, `Lifted2DSBDO`, `DiagSBDO` | `EPDO`, `EPDO_shared`, `PEPDOOpen` | `NDM`, `DeepEPDO`, `EPDOxNDM` |

Deep feedforward networks are `flax.linen.Sequential` stacks of the netketx layers; `DeepEPS` needs at least a 4 × 4 lattice. `Product` multiplies amplitudes by adding the log outputs of models that read the same configuration. Add an ansatz by adding one entry to `PURE` or `MIXED`; [tests/test_ansatz.py](../../tests/test_ansatz.py) then checks that it takes a finite SR update.

## Protocol

`experiment` builds the model, then reuses the spin-SBS [driver factory](../spin_sbs/ising.py) (`driver_for`) and [training and validation](../spin_sbs/study.py) (`fit`), so every ansatz sees the same Hamiltonian (coupling −1, transverse field 3), the same samplers and SR conventions, and the same frozen-state validation on fresh chains. The [spin-SBS README](../spin_sbs/README.md) documents those conventions and their limits: the Rényi SR adapter is for real parameters, and energy alone does not rank Rényi free energies.

Default budget: bond dimension 2, 100 updates with 512 samples on 16 chains, validation with 2,048 draws. The notebook numbers are a smoke comparison at that budget, not converged benchmarks.
