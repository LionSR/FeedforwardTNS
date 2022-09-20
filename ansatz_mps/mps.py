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

# from wdphy16


class MPS(nn.Module):
    r"""
    A Matrix Product State (MPS) for a quantum state of discrete
    degrees of freedom, wrapped as Jax machine.
    The MPS is defined as
    .. math:: \Psi(s_1,\dots s_N) = \mathrm{Tr} \left[ A[s_1]\dots A[s_N] \right] ,
    for arbitrary local quantum numbers :math:`s_i`, where :math:`A[s_1]` is a matrix
    of dimension (bdim,bdim), depending on the value of the local quantum number :math:`s_i`.
    """
    
    hilbert: AbstractHilbert
    """Hilbert space on which the state is defined."""
    graph: AbstractGraph
    """The graph on which the system is defined."""
    bond_dim: int
    """Virtual dimension of the MPS tensors."""
    diag: bool = False
    """Whether or not to use diagonal matrices in the MPS tensors."""
    symperiod: bool = None
    """
    Periodicity in the chain of MPS tensors.
    The chain of MPS tensors is constructed as a sequence of identical
    unit cells consisting of symperiod tensors. if None, symperiod equals the
    number of physical degrees of freedom.
    """
    param_dtype: Any = jnp.complex128
    """complex or float, whether the variational parameters of the MPS are real or complex."""
    
    no_phase: bool = False
    
    def setup(self):
        L = self.hilbert.size
        d = self.hilbert.local_size
        D = self.bond_dim
        
        self._L = L
        self._phys_dim = d
        
        self.left_boundary = jnp.ones((D,), dtype=self.param_dtype)
        self.right_boundary = jnp.ones((D,), dtype=self.param_dtype)
        
        A_init = normal(stddev=1 / sqrt(D))
        self.A = self.param("A", A_init, (L, d, D, D), self.param_dtype)
        
    def _preprocess_dim(self, inputs):
        if inputs.ndim == 1:
            inputs = jnp.expand_dims(inputs, axis=0)
        return inputs
        
    @nn.compact
    def __call__(self, inputs):
        inputs = self._preprocess_dim(inputs)
        return _call(self, inputs)
        
        

        
        

def _update_h_p_single(model, inputs, i, h, counts):
    L = model.hilbert.size
    qn = model.hilbert.states_to_local_indices(inputs)

    qn_i = qn[model.reorder_prev[i]]
    h = h[qn_i]
    h = _get_new_h(model, h, i)
    h = _normalize_h(h)

    p = _get_p(model, h, i)

    counts = gpu_cond(
        i != model.reorder_idx[0],
        lambda _: counts.at[qn_i].add(1),
        lambda _: counts,
        None,
    )
    
    # if model.zero_mag:
    # p = jnp.where(counts < L // 2, p, model.eps)

    return p, h, counts

@dispatch
def _call_single(model: MPS, inputs):
    qn = model.hilbert.states_to_local_indices(inputs)

    def scan_func(carry, i):
        h, log_psi, counts = carry
        p_i, h, counts = _update_h_p_single(model, inputs, i, h, counts)
        p_i /= p_i.sum()
        p_i = p_i[qn[i]]
        log_psi += jnp.log(p_i) / 2
        return (h, log_psi, counts), None
    
    L = self.hilbert.size
    d = model.hilbert.local_size
    D = model.bond_dim

    h = jnp.full((d, D), model.left_boundary)
    if model.no_phase:
        log_psi = jnp.zeros((), dtype=dtype_real(model.param_dtype))
    else:
        log_psi = jnp.zeros((), dtype=dtype_complex(model.param_dtype))
    counts = jnp.zeros((d,), dtype=jnp.int32)

    # (h, log_psi, _), _ = lax.scan(scan_func, (h, log_psi, counts), model.reorder_idx)
    (h, log_psi, _), _ = lax.scan(scan_func, (h, log_psi, counts), jnp.arange(L))

    if not model.no_phase:
        i = model.reorder_idx[-1]
        phi = h[qn[i]] @ model.right_boundary
        log_psi += jnp.angle(phi) * 1j

    return log_psi

# inputs: (batch_size, L)
_call = jax.vmap(_call_single, in_axes=(None, 0))