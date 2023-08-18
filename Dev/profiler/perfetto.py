# Ran with

# export JAX_PLATFORM_NAME=cpu
# export LD_LIBRARY_PATH=/mpcdf/soft/SLE_15/packages/x86_64/cuda/11.6.2/extras/CUPTI/lib64:$LD_LIBRARY_PATH

import jax

with jax.profiler.trace("tmp/jax-trace", create_perfetto_link=True):
    # Run the operations to be profiled
    key = jax.random.PRNGKey(0)
    x = jax.random.normal(key, (5000, 5000))
    y = x @ x
    y.block_until_ready()