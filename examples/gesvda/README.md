# gesvda: batched thin SVD on NVIDIA GPUs through XLA FFI

On CUDA, `jnp.linalg.svd` loops over the matrices of a batch once they exceed 32 × 32, the limit of cuSOLVER's `gesvdjBatched`. cuSOLVER also has `gesvdaStridedBatched`, batched at any size, which JAX does not expose ([jax discussion 17609](https://github.com/jax-ml/jax/discussions/17609)). This directory binds it as an XLA FFI call: one C++ handler ([gesvda_ffi.cc](gesvda_ffi.cc)), loaded with `ctypes` and registered with `jax.ffi` ([\_\_init\_\_.py](__init__.py)). It is an optional extension; nothing in `netketx` uses it.

**It does not beat the Gram-matrix route.** gesvda diagonalises A†A, so its accuracy is that of `netketx.nn.svd_eigh` (singular values below √ε of the largest are noise), and it is slower. Milliseconds for 1024 float64 matrices:

| Device | Route | 32 × 128 | 72 × 432 | 128 × 1024 |
|---|---|---|---|---|
| V100 | gesvda | 69 | 94 | 144 |
| V100 | eigh of A A† | 3.5 | 24 | 51 |
| V100 | `jnp.linalg.svd` | 1329 | | |
| A100 | gesvda | 66 | 107 | 129 |
| A100 | eigh of A A† | 1.8 | 13 | 29 |
| A100 | `jnp.linalg.svd` | 1553 | 5280 | |

In float32 the singular values stay accurate to about 1e-4, but the singular vectors are those of A†A in single precision: a Gaussian 32 × 128 matrix is reconstructed to about 1e-3 only. Use float64.

~~~sh
bash examples/gesvda/build.sh           # g++ (or $CXX) with C++17; writes libgesvda_ffi.so here
python -m pytest examples/gesvda        # on a CUDA device; skipped elsewhere
~~~

The build needs no CUDA toolkit: headers and libraries come from the `jax[cuda12]` wheels of the active environment.

~~~python
from examples import gesvda

U, S, Vh = gesvda.svd(blocks)  # as jnp.linalg.svd(blocks, full_matrices=False)
residual, info = gesvda.residuals(blocks)  # ‖A − U S Vh‖ and cuSOLVER's flag per matrix
~~~

Limits: CUDA only (ROCm would need rocSOLVER's `gesvdj_strided_batched`), float32 and float64, and batch × r × c below 2³¹.
