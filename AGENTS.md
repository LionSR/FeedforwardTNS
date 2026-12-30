# Guide for contributors and agents

`netketx` adds tensor network states and density operators to [NetKet](https://www.netket.org), with samplers, estimators and drivers that use their structure. The [README](README.md) shows how to use it. This guide says where code belongs and which rules the code relies on.

## 1. Where code belongs

| Packages in `netketx/`, in the order of their layers | Content |
|---|---|
| `_batch`, `_terms`, `_triton` | evaluation in chunks and on all devices, the local terms of NetKet's operators, calls of Triton kernels |
| `jax`, `nn`, `observable` | derivatives of raw amplitudes, singular value decompositions with safe derivatives, entropies and free energies as observables |
| `chains`, `peps`, `optimizer` | products of matrix product chains and contractions of open PEPS through boundary environments, both with their kernels, metrics of stochastic reconfiguration for raw amplitudes |
| `models` | every ansatz as a Flax module |
| `operator`, `sampler` | Hamiltonians, operators that reuse partial contractions (`NetworkOperator`), samplers and their rules |
| `vqs` | variational states of raw amplitudes and of density operators, with their estimators |
| `driver`, `callbacks` | optimization and imaginary-time evolution, conditions that stop a run |
| `experiment` | typed configurations, runs on disk and the command line |

A package imports only packages that stand before it in this table, and never inside a function. `tests/test_layers.py` checks this.

- Code that a second ansatz or script would need goes into the library, with a test. Code for one study stays in `examples/`.
- Job scripts, names and paths of clusters, and the folders of runs stay out of the repository. The results that a README or a notebook shows may be stored beside it as a small CSV table.
- A change also removes what it makes useless: old functions, options, tests and examples.

## 2. NetKet comes first

- Look for a function in NetKet before writing one. Extend NetKet through its own interfaces: multiple dispatch on states and operators, methods of samplers and rules, drivers and callbacks, and its names of arguments. A wrapper is the last choice.
- Use NetKet's drivers and integrators for optimization and time evolution, and subclass them instead of writing a loop.
- `pyproject.toml` pins one development commit of NetKet. To move the pin, read what changed upstream, run the tests, and compare estimates at a fixed seed and run times after compilation.
- Do not copy or port code under the GPL. Write the algorithm from its paper.

## 3. Conventions

- **Amplitudes.** With `log_mode=True` a model returns the logarithm of its amplitude, as in NetKet. Otherwise it returns the signed amplitude itself, which `MCStatePsi`, `MCMixedStateRho` and `netketx.jax` differentiate. New code uses logarithms. The raw path stays, because published calculations use it.
- **Density operators.** A model reads the row and the column configuration as one array (s, s′) and returns the matrix element of ρ̃ = ΨΨ†, which is not normalized.
- **Values.** `state.expect(H)` is the total energy, and entropies are in nats. A table says whether a number is a total or per site. In comparisons with [gaussianx](https://github.com/LionSR/gaussianx) its [notation](https://github.com/LionSR/gaussianx/blob/main/NOTATION.md) holds.
- **Parameters are a file format.** Checkpoints and `models/surgery.py` rely on the names, the shapes and the reference points of all parameters, and the random start depends on the names. A refactoring leaves them as they are, and with them the results at a fixed seed.

## 4. Numerical rules

- Samples and local indices are often `int8`. Convert them to `int32` before arithmetic such as `s * d + t`, which otherwise overflows without a warning.
- `chunk_size` counts samples per device. Evaluate many configurations with `_batch.in_chunks`, which works with and without a chunk size and on several devices. The function given to it must not close over arrays.
- For real parameters and a complex output `netket.jax.vjp` makes separate backward passes for the real and the imaginary part. If only the real part is needed, differentiate only the real part.
- Read a tensor at a physical index with `models._chain.pick`, and an array that also has an axis of samples with `pick` of `chains/kernels/einsum.py`. The transpose of plain indexing is slow on a GPU.
- Differentiate singular value decompositions with those of `netketx.nn`, and use the policy `STORE_FACTORS` under `jax.checkpoint`. Otherwise a GPU can repeat the decomposition with other phases, and the gradient is wrong.
- Code runs on a CPU, on CUDA and on ROCm. A kernel for one of them, such as those in Triton, stands next to an implementation for all (`chains/kernels`). gaussianx lists [further differences between CPUs and GPUs](https://github.com/LionSR/gaussianx/blob/main/AGENTS.md#precision-devices-and-dependencies).
- Look for a better algorithm first, then measure, and only then tune a kernel.

## 5. Experiments and stored runs

- The name of a run is a hash of all fields of its configuration except `steps`. **Never add a field to a struct that exists**, not even one with a default, because all earlier runs would get new names. Add a new class to the union, or a new value to a `Literal`.
- Settings that change only the cost, such as chunk sizes, belong to `Resources`, which the hash ignores.
- A new ansatz becomes available by a class in `experiment/ansatz.py` that is listed in `AnyAnsatz`. The tests and `examples/ansatz` then include it.

## 6. Checks

~~~sh
uv pip install -e '.[test]'                       # once
uvx pre-commit install                            # ruff on every commit; a commit stops when the hooks fix files
python -m pytest -q tests/test_models.py          # while working: the files that cover the change
JAX_PLATFORMS=cpu JAX_NUM_CPU_DEVICES=2 python -m pytest -q -n 4 --dist worksteal    # everything, as in CI
~~~

- The [workflow](.github/workflows/spin-vmc.yml) runs everything for every pull request on two logical CPU devices. Compiling takes most of this time, so it starts from the programs that the last run on `main` compiled. It tests neither several hosts nor a GPU: say in the pull request what ran on a GPU.
- Compare with an independent result: exact diagonalization, a sum over all configurations or a dense contraction of a small system, or the estimate of NetKet for the same samples. Do not compare with numbers that an older version printed.
- Test an estimator or a kernel with and without chunks.
- An environment imports the checkout that is installed in it. In a second worktree `python -m pytest` uses the code of that worktree, because `python -m` looks into the current directory first. For a script, put the worktree first in `PYTHONPATH`.
