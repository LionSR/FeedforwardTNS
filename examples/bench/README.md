# Model benchmarks

Timing and memory of the [experiment catalogue](../../netketx/experiment/ansatz.py), independent of any machine. Run from the repository root:

~~~sh
python -m examples.bench models --out main.json --label main    # on the main checkout
python -m examples.bench models --out pr.json --label pr        # on the branch under test
python -m examples.bench compare main.json pr.json > comparison.md
python -m examples.bench svd --dtype float32
~~~

`models` times the forward pass, the parameter gradient and the per-sample Jacobian of every case: the median of `--repeats` calls after one compiling call, with the peak device memory (where the backend reports it) and the peak host memory. The JSON holds `meta` and `results[case][op]`, so runs from several machines can be collected and compared.

| Option | Meaning |
|---|---|
| `--cases table` | one representative size per family (default) |
| `--cases sweep` | chain and string-bond families over the bond dimension |
| `--cases big` | sizes that approach a 128 GB device at batch 4096 |
| `--batch`, `--jac-batch` | samples for forward and gradient, and for the Jacobian |
| `--only`, `--skip` | families (`MPS DiagSBS`) or full case names |
| `--ops` | a subset of `forward gradient jacobian` |
| `--dtype` | parameter dtype of every ansatz, e.g. `float32` |
| `--isolate case` | one process per case, so its peak memory starts from zero |
| `--isolate op` | one process per case and operation |

A [case](cases.py) is a catalogue ansatz and a lattice as plain data, `case("MPS", 64, bond_dim=16)`; add one to `TABLE`, `SWEEP` or `BIG`. From Python, `examples.bench.models.benchmark(model, hilbert, mixed)` times any Flax module.

`compare` prints a Markdown table of the cases two runs share, with speed-up factors; a failed operation shows its error type.

`svd` compares batched thin-SVD routes at the PEPS truncation shapes (2D² × 2D³): time per batch and, against float64 LAPACK on the host, the errors of the singular values, the residual and the orthogonality. See [svd.py](svd.py) for the routes.
