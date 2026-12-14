#!/bin/bash
# Build libgesvda_ffi.so next to this script. Needs nvcc (CUDA >= 11.x), a C++17 host compiler and a JAX
# install with its FFI headers (jax.ffi.include_dir()); links the cuSOLVER that the JAX wheel ships.
#   module load gcc/12 cuda/13.2; source venv/bin/activate; bash Dev/gesvda/build.sh
set -euo pipefail
cd "$(dirname "$0")"
INC=$(python -c "import jax; print(jax.ffi.include_dir())")
CUL=$(python - <<'PY'
import glob, os, nvidia
for base in nvidia.__path__:
    hits = glob.glob(os.path.join(base, "*", "lib", "libcusolver.so*"))
    if hits:
        print(os.path.dirname(hits[0])); break
PY
)
SO=$(basename "$(ls "$CUL"/libcusolver.so.* | head -1)")
nvcc -O2 -std=c++17 -shared -Xcompiler -fPIC ${NVCC_CCBIN:+-ccbin "$NVCC_CCBIN"} -I"$INC" gesvda_ffi.cu -o libgesvda_ffi.so -L"$CUL" -l:"$SO" -Xlinker -rpath="$CUL"
nm -D libgesvda_ffi.so | grep -q gesvda_f64 && echo "built $(pwd)/libgesvda_ffi.so against $CUL/$SO"
