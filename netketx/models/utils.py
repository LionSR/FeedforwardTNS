import jax.numpy as jnp
import numpy as np


def local_indices(hilbert, x):
    """Flatten the batch axes: [..., n] -> (integer labels [batch, n], batch shape)."""
    x = jnp.atleast_2d(x)
    labels = hilbert.states_to_local_indices(x.reshape(-1, x.shape[-1]))
    return labels, x.shape[:-1]


def local_indices_mixed(hilbert, x):
    """Split [..., 2n] into row and column labels [batch, n] and the batch shape."""
    labels, batch_shape = local_indices(hilbert, x)
    return *jnp.split(labels, 2, axis=-1), batch_shape


def lattice_shape(sites, rank):
    """Side lengths of the hypercubic lattice with ``sites`` sites."""
    side = round(sites ** (1 / rank))
    if side**rank != sites:
        raise ValueError(
            f"{sites} sites do not form a hypercubic lattice in {rank} dimensions."
        )
    return (side,) * rank


def snake_orderings(N):
    """Four orderings of the sites of an L x L lattice.

    The first and the third are snakes along the rows, one from each side. The second
    and the fourth read the array of the first snake column by column, so that
    consecutive sites are in general not neighbors. Trained parameters depend on this
    choice; ``strings(shape, "snakes")`` gives a nearest-neighbor path along every axis.
    """
    snake = np.arange(N).reshape(lattice_shape(N, 2))
    snake[1::2] = snake[1::2, ::-1]
    return tuple(
        path.flatten()
        for path in (snake, snake.T, np.fliplr(snake), np.flipud(snake.T))
    )
