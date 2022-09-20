import jax
from jax import lax
from jax import numpy as jnp
from jax.nn.initializers import normal
from jax.scipy.linalg import eigh

from typing import Any


from .gpu_cond import gpu_cond


def canonize_mps(M, *, eps=1e-15):
    def scan_func(_, m):
        mm = jnp.einsum("iab,iac->bc", m.conj(), m)
        lam, u = eigh(mm)
        u /= jnp.sqrt(jnp.abs(lam)) + eps
        m = jnp.einsum("iab,bc->iac", m, u)
        return None, m

    _, M = lax.scan(scan_func, None, M)
    return M


def norm_mps(M, left_boundary, right_boundary):
    def scan_func(p, m):
        p = jnp.einsum("ab,iac,ibd->cd", p, m.conj(), m)
        return p, None

    p = jnp.einsum("a,b->ab", left_boundary.conj(), left_boundary)
    # M = M[reorder_idx]
    p, _ = lax.scan(scan_func, p, M)
    p = jnp.einsum("ab,a,b->", p, right_boundary.conj(), right_boundary).real
    return p


def wrap_M_init_canonize(M_init, left_boundary, right_boundary):
    def wrapped_M_init(*args):
        M = M_init(*args)
        L = M.shape[0]
        M = canonize_mps(M)
        p = norm_mps(M, left_boundary, right_boundary)
        M = M * p ** (-1 / (2 * L))
        return M

    return wrapped_M_init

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
    bond_dim: int
    """Virtual dimension of the MPS tensors."""
    diag: bool = False
    """Whether or not to use diagonal matrices in the MPS tensors."""
    param_dtype: Any = jnp.complex128
    """complex or float, whether the variational parameters of the MPS are real or complex."""
    
    
    def setup(self):
        L = self.hilbert.size
        d = self.hilbert.local_size
        D = self.bond_dim
        
        self._L = L
        self._phys_dim = d
        
        self.left_boundary = jnp.ones((D,), dtype=self.param_dtype)
        self.right_boundary = jnp.ones((D,), dtype=self.param_dtype)
        
        A_init = normal(stddev=1 / sqrt(D))
        A_init = wrap_A_init_canonize(A_init, self.left_boundary, self.right_boundary)
        self.A = self.param("A", A_init, (L, d, D, D), self.param_dtype)
        
        