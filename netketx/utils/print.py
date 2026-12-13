import jax


def mpi_print(*args, **kwargs):
    """Keep the old logging entry point; print only on the first JAX process."""
    if jax.process_index() == 0:
        print(*args, **kwargs)
