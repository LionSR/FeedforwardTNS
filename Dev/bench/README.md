# Model benchmarks

Reusable timing and memory measurements of the `netketx` models, independent of any machine.

```sh
python Dev/bench/bench_models.py --out main.json --label main            # on the main checkout
python Dev/bench/bench_models.py --out pr.json --label pr                # on the branch under test
python Dev/bench/compare.py main.json pr.json > comparison.md
```

`bench_models.py` times, for every case, the forward pass, the parameter gradient and the per-sample
Jacobian (median of `--repeats` calls after one compiling call), and records the peak device memory
and host RSS after each operation. Results are JSON (`meta` plus `results[case][op]`), so they can be
collected from any number of machines and compared or plotted later.

| Option | Meaning |
|---|---|
| `--cases table` | one representative size per model family (default) |
| `--cases sweep` | chain and string-bond models over bond dimensions |
| `--cases big` | sizes that approach a 128 GB device at batch 4096 |
| `--batch`, `--jac-batch` | samples for forward/gradient and for the Jacobian |
| `--only`, `--skip` | model families (`MPSOpen,DiagSBS`) or full case names |
| `--ops` | subset of `forward,gradient,jacobian` |
| `--isolate` | one child process per case, so the allocator and peak statistics start from zero |
| `--per-op` | with `--isolate`: one child process per case and operation (peak memory per operation) |

Add a case by appending to `table_cases`, `sweep_cases` or `big_cases`, or import
`benchmark(model, mixed, batch=..., jac_batch=..., repeats=...)` from another script to time any
module with a `hilbert` attribute.

`compare.py` prints a Markdown before/after table with speed-up factors; failures are shown by reason.

Batched linear algebra at PEPS truncation shapes lives in `Dev/svd_bench/`:
`bench_batched_linalg.py` (eigh / QR / SVD algorithms per backend) and `bench_svd_alt.py` (speed and
accuracy of batched SVD routes against LAPACK, including an optional cuSOLVER gesvda FFI extension).
