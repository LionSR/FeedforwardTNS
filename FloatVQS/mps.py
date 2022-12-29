from typing import Any
import warnings

import igraph as ig
from flax import linen as nn
import jax
from jax import numpy as jnp
import numpy as np
from jax.nn.initializers import normal

from netket.utils import deprecate_dtype
from netket.graph import AbstractGraph, Chain
from netket.hilbert import AbstractHilbert
from netket.utils.types import NNInitFunc

from functools import partial



class MPSOpen(nn.Module):
    r"""
    An open Matrix Product State (MPS) for a quantum state of discrete
    degrees of freedom, wrapped as Jax machine.
    The MPS is defined as
    .. math:: \Psi(s_1,\dots s_N) = \mathrm{Tr} \left[ A[s_1]\dots A[s_N] \right] ,
    for arbitrary local quantum numbers :math:`s_i`, where :math:`A[s_1]` is a matrix
    of dimension (bdim,bdim), depending on the value of the local quantum number :math:`s_i`.
    """

    hilbert: AbstractHilbert
    """Hilbert space on which the state is defined."""
    bond_dim: int
    """Virtual dimension of the MPS tensors."""
    diag: bool = False
    """Whether or not to use diagonal matrices in the MPS tensors."""
    kernel_init: NNInitFunc = normal(
        stddev=0.01
    )  # default standard deviation equals 1e-2
    """the initializer for the MPS weights."""
    param_dtype: Any = np.complex64
    """complex or float, whether the variational parameters of the MPS are real or complex."""

    def setup(self):
        L = self.hilbert.size
        d = self.hilbert.local_size
        D = self.bond_dim

        self._L = L
        self._d = d
        self._D = D

        # self.left_tensors = self.param("left_tensors", self.kernel_init, (d, D), self.param_dtype)
        # self.right_tensors = self.param("right_tensors", self.kernel_init, (d, D), self.param_dtype)

        iden_LRtensors = jnp.ones((d, D), dtype=self.param_dtype)
        self.left_tensors = (
            self.param("left_tensors", self.kernel_init, (d, D), self.param_dtype)
            + iden_LRtensors
        )
        self.right_tensors = (
            self.param("right_tensors", self.kernel_init, (d, D), self.param_dtype)
            + iden_LRtensors
        )

        # determine shape of unit cell
        if self.diag:
            unit_cell_shape = (L - 2, d, D)
        else:
            unit_cell_shape = (L - 2, d, D, D)

        # define diagonal tensors with correct unit cell shape
        if self.diag:
            iden_tensors = jnp.ones((L, d, D), dtype=self.param_dtype)
        else:
            iden_tensors = jnp.repeat(
                jnp.eye(D, dtype=self.param_dtype)[jnp.newaxis, :, :],
                (L - 2) * d,
                axis=0,
            )
            iden_tensors = iden_tensors.reshape(L - 2, d, D, D)

        self.middle_tensors = (
            self.param(
                "middle_tensors", self.kernel_init, unit_cell_shape, self.param_dtype
            )
            + iden_tensors
        )
    
    # @partial(static_argnums=(2,))
    def __call__(self, x):
        # expand diagonal to square matrices if diagonal mps
        if self.diag:
            middle_tensors = jnp.einsum(
                "ijk,kl->ijkl",
                self.middle_tensors,
                jnp.eye(self.middle_tensors.shape[-1]),
            )
        else:
            middle_tensors = self.middle_tensors

        # all_tensors = jnp.tile(middle_tensors, (1, 1, 1, 1))
        left_tensors = self.left_tensors
        right_tensors = self.right_tensors

        x_shape = x.shape
        if len(x_shape) == 1:  # batch size is one
            x = jnp.expand_dims(x, 0)
        if jnp.ndim(x) != 2:
            x = x.reshape((-1, x_shape[-1]))

        # transform input to indices 
        qn_x = self.hilbert.states_to_local_indices(x)

        #         def trace_mps(tensors, qn):
        #             left_tensors, middle_tensors, right_tensors = tensors
        #             edge = left_tensors[qn[1], :]
        #             def scan_func(edge, pair):
        #                 tensor, qn = pair
        #                 edge = edge @ tensor[qn, :]
        #                 return edge, None

        #             edge, _  = jax.lax.scan(scan_func, edge, (middle_tensors, qn[1:-1]))
        #             edge = right_tensors[qn[-1], :] @ edge
        #             return edge

        #         ψ = jax.vmap(trace_mps, (None, 0))((left_tensors, middle_tensors, right_tensors), qn_x)

        def trace_mps(qn):
            edge = left_tensors[qn[1], :]

            def scan_func(edge, pair):
                tensor, qn = pair
                edge = edge @ tensor[qn, :]
                return edge, None

            edge, _ = jax.lax.scan(scan_func, edge, (middle_tensors, qn[1:-1]))
            edge = right_tensors[qn[-1], :] @ edge
            return edge

        ψ = jax.vmap(trace_mps)(qn_x)
        return ψ
    
        # if log:
        #     return jnp.log(ψ)
        # else:
        #     return ψ
        # return jnp.log(ψ)
