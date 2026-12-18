#!/bin/bash
# Build libgesvda_ffi.so next to this script with the host C++17 compiler ($CXX, default g++).
# Headers and libraries come from the active JAX install: its XLA FFI headers and the
# nvidia-*-cu12 wheels of jax[cuda12]. No CUDA toolkit is needed.
set -euo pipefail
cd "$(dirname "$0")"
flags=$(python - <<'PY'
from pathlib import Path

import jax
import nvidia

root = next(Path(p) for p in nvidia.__path__ if (Path(p) / "cusolver").is_dir())
print(f"-I{jax.ffi.include_dir()}")
for include in root.glob("*/include"):
    print(f"-I{include}")
for package, name in (("cusolver", "libcusolver.so.*"), ("cuda_runtime", "libcudart.so.*")):
    library = next((root / package / "lib").glob(name))
    print(f"-L{library.parent} -l:{library.name} -Wl,-rpath,{library.parent}")
PY
)
# shellcheck disable=SC2086
"${CXX:-g++}" -O2 -std=c++17 -shared -fPIC $flags gesvda_ffi.cc -o libgesvda_ffi.so
echo "built $(pwd)/libgesvda_ffi.so"
