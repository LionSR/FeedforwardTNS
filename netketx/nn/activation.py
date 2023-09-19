import jax
import jax.numpy as jnp
from netket.jax import dtype_complex


@jax.custom_vjp
def custom_log(x):
    dtype_cplx = dtype_complex(x)
    return jnp.log(x.astype(dtype_cplx))


def custom_log_fwd(x):
    return custom_log(x), x


def custom_log_bwd(res, g):
    x = res
    return (g / x,)


custom_log.defvjp(custom_log_fwd, custom_log_bwd)
