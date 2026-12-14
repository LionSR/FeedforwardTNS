# gesvda: batched thin SVD on NVIDIA GPUs through XLA FFI

`jnp.linalg.svd` on CUDA loops over the matrices of a batch once they exceed 32×32 (cuSOLVER's
`gesvdjBatched` limit); at 1024 matrices of 72×432 that is 5 s on an A100. cuSOLVER also provides
`gesvdaStridedBatched`, batched for any size, which JAX does not expose
([jax discussion 17609](https://github.com/jax-ml/jax/discussions/17609)). This directory binds it
as an XLA FFI custom call: 70 lines of C++ (`gesvda_ffi.cu`), loaded with `ctypes` and registered
with `jax.ffi` (`gesvda.py`). No nanobind, no jaxlib rebuild.

What it is and is not: gesvda approximates the SVD by diagonalising `A^T A`, so its accuracy equals the
Gram-matrix route `svd_type="eigh"` (singular values below `sqrt(eps) * s_1` are noise) and it is about
4–40× slower than that route (A100, float64, 1024 matrices: 66 / 107 / 129 ms for 32×128 / 72×432 /
128×1024 against 1.8 / 13 / 29 ms for Gram eigh), while 20–50× faster than the looping `jnp.linalg.svd`.
In float32 the singular values stay accurate to about 1e-4, but the singular vectors are those of
`A^T A` in single precision: for a well-separated spectrum the reconstruction is exact to rounding, for
a dense spectrum (Gaussian 32×128) it is off by about 1e-3. Use float64. Measurements and the full
comparison are in `Dev/svd_bench/bench_svd_alt.py` and the report linked from PR #7.

```sh
module load gcc/12 cuda/13.2            # any CUDA >= 11.x with a C++17 host compiler
source venv/bin/activate                # JAX with the CUDA plugin
bash Dev/gesvda/build.sh                # writes Dev/gesvda/libgesvda_ffi.so
python -m pytest Dev/gesvda             # on a GPU node
```

```python
import sys; sys.path.append("Dev/gesvda")
import gesvda
U, S, Vh = gesvda.svd(blocks)           # (..., r, c) -> same shapes as jnp.linalg.svd(full_matrices=False)
res, info = gesvda.residuals(blocks)    # ||A - U S Vh||_F per matrix and cuSOLVER's convergence flag
```

`gesvda.svd` has the signature of `jnp.linalg.svd(x, full_matrices=False)`, so it can replace the primal
call inside `netketx/nn/svd_safe.py`'s custom VJP. Limits: CUDA only (ROCm would need rocSOLVER's
`gesvdj_strided_batched`), float32/float64, `batch * r * c < 2^31`.
