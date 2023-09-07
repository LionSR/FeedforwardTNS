from typing import Any, Optional

from flax import linen as nn
import jax
from jax import numpy as jnp

from jax.nn.initializers import normal

from netket.hilbert import HomogeneousHilbert
from netket.utils.types import NNInitFunc
from netket.jax import dtype_complex

from math import isqrt


class PEPSOpenExact(nn.Module):
    hilbert: HomogeneousHilbert
    """Hilbert space on which the state is defined."""
    bond_dim: int
    Lx: Optional[int] = None
    Ly: Optional[int] = None
    kernel_init: NNInitFunc = normal(stddev=0.01)
    param_dtype: Any = jnp.float64
    log_mode: bool = False

    def setup(self):
        N, d, D = self.hilbert.size, self.hilbert.local_size, self.bond_dim
        self._N, self._d, self._D = N, d, D
        if self.Lx is None and self.Ly is None:
            L = isqrt(N)
            Lx = L
            Ly = L
            self._L = L
            self._Lx = Lx
            self._Ly = Ly

        self.param_dtype_cplx = dtype_complex(self.param_dtype)

        # Left up corner
        self.left_up_corner = self.param("left_up_corner", self.kernel_init, (d, D, D), self.param_dtype)

        # Up border
        self.up_border = self.param("up_border", self.kernel_init, (L - 2, d, D, D, D), self.param_dtype)

        # Right up corner
        self.right_up_corner = self.param("right_up_corner", self.kernel_init, (d, D, D), self.param_dtype)

        # Left border
        self.left_border = self.param("left_border", self.kernel_init, (L - 2, d, D, D, D), self.param_dtype)

        # Right border
        self.right_border = self.param("right_border", self.kernel_init, (L - 2, d, D, D, D), self.param_dtype)

        # Left down corner
        self.left_down_corner = self.param("left_down_corner", self.kernel_init, (d, D, D), self.param_dtype)

        # Down border
        self.down_border = self.param("down_border", self.kernel_init, (L - 2, d, D, D, D), self.param_dtype)

        # Right down corner
        self.right_down_corner = self.param("right_down_corner", self.kernel_init, (d, D, D), self.param_dtype)

        # Grid
        self.grid_tensors = self.param("grid", self.kernel_init, (L - 2, L - 2, d, D, D, D, D), self.param_dtype)

    def __call__(self, x):
        x = jnp.atleast_2d(x)
        x_shape = x.shape
        if x.ndim > 2:
            x = jax.lax.collapse(x, 0, 2)
        qn_x = self.hilbert.states_to_local_indices(x)
        qn_x = qn_x.reshape((-1, self._L, self._L))

        ψ = jax.vmap(self.contract_peps)(qn_x)
        ψ = ψ.reshape(x_shape[:-1])

        if self.log_mode:
            return jnp.log(ψ.astype(self.param_dtype_cplx))
        else:
            return ψ

    def contract_peps(self, qn):
        D = self._D
        L = self._L

        boundary_left_up = self.left_up_corner[qn[0, 0], ...]
        boundary_left_down = self.left_down_corner[qn[-1, 0], ...]

        boundary_right_up = self.right_up_corner[qn[0, -1], ...]
        boundary_right_down = self.right_down_corner[qn[-1, -1], ...]

        def select_tensor(tensor, index):
            return tensor[index, ...]

        def contract_middle_mpo_mps_tensor_up(mpo_tensor, mps_tensor):
            return jnp.einsum("ijkl,mni->jmknl", mpo_tensor, mps_tensor)

        def contract_middle_mpo_mps_tensor_down(mpo_tensor, mps_tensor):
            return jnp.einsum("ijkl,mnl->mjnki", mpo_tensor, mps_tensor)

        boundary_middle_up = jax.vmap(select_tensor)(self.up_border, qn[0, 1:-1])
        boundary_middle_down = jax.vmap(select_tensor)(self.down_border, qn[-1, 1:-1])

        for idx in range(self._L // 2 - 1):
            # print(f"\nidx = {idx}")
            Dp = D ** (idx + 2)

            left_border_up_selected = self.left_border[idx, qn[idx + 1, 0], ...]
            left_border_down_selected = self.left_border[-idx - 1, qn[-idx - 2, 0], ...]
            # print(f"left_border_up_selected.shape = {left_border_up_selected.shape}")
            # print(f"left_border_down_selected.shape = {left_border_down_selected.shape}")

            right_border_up_selected = self.right_border[idx, qn[idx + 1, -1], ...]
            right_border_down_selected = self.right_border[-idx - 1, qn[-idx - 2, -1], ...]
            # print(f"right_border_up_selected.shape = {right_border_up_selected.shape}")
            # print(f"right_border_down_selected.shape = {right_border_down_selected.shape}")

            boundary_left_up = jnp.einsum("ijl,mi->jml", left_border_up_selected, boundary_left_up)
            boundary_left_down = jnp.einsum("ijl,ml->mji", left_border_down_selected, boundary_left_down)
            # print(f"boundary_left_up.shape = {boundary_left_up.shape}")
            # print(f"boundary_left_down.shape = {boundary_left_down.shape}")

            boundary_right_up = jnp.einsum("ijl,mi->jml", right_border_up_selected, boundary_right_up)
            boundary_right_down = jnp.einsum("ijl,ml->mji", right_border_down_selected, boundary_right_down)
            # print(f"boundary_right_up.shape = {boundary_right_up.shape}")
            # print(f"boundary_right_down.shape = {boundary_right_down.shape}")

            boundary_left_up = boundary_left_up.reshape([Dp, D])
            boundary_left_down = boundary_left_down.reshape([Dp, D])
            boundary_right_up = boundary_right_up.reshape([Dp, D])
            boundary_right_down = boundary_right_down.reshape([Dp, D])
            # print(f"boundary_left_up.shape = {boundary_left_up.shape}")
            # print(f"boundary_left_down.shape = {boundary_left_down.shape}")
            # print(f"boundary_right_up.shape = {boundary_right_up.shape}")
            # print(f"boundary_right_down.shape = {boundary_right_down.shape}")

            grid_middle_up_selected = jax.vmap(select_tensor)(self.grid_tensors[idx, :], qn[idx + 1, 1:-1])
            grid_middle_down_selected = jax.vmap(select_tensor)(self.grid_tensors[-idx - 1, :], qn[-idx - 2, 1:-1])

            # print(f"grid_middle_up_selected.shape = {grid_middle_up_selected.shape}")
            # print(f"grid_middle_down_selected.shape = {grid_middle_down_selected.shape}")

            boundary_middle_up = jax.vmap(contract_middle_mpo_mps_tensor_up)(grid_middle_up_selected, boundary_middle_up)
            boundary_middle_down = jax.vmap(contract_middle_mpo_mps_tensor_down)(grid_middle_down_selected, boundary_middle_down)

            # print(f"boundary_middle_up.shape = {boundary_middle_up.shape}")
            # print(f"boundary_middle_down.shape = {boundary_middle_down.shape}")

            boundary_middle_up = boundary_middle_up.reshape([L - 2, Dp, Dp, D])
            boundary_middle_down = boundary_middle_down.reshape([L - 2, Dp, Dp, D])

            # print(f"boundary_middle_up.shape = {boundary_middle_up.shape}")
            # print(f"boundary_middle_down.shape = {boundary_middle_down.shape}")

        left_edge = jnp.einsum("il,jl->ji", boundary_left_up, boundary_left_down)
        right_edge = jnp.einsum("il,jl->ji", boundary_right_up, boundary_right_down)

        @jax.checkpoint
        def scan_func(edge, pair):
            tensor_up, tensor_down = pair
            triangle_tensor = jnp.einsum("ji,ikl->jkl", edge, tensor_up)
            edge = jnp.einsum("jkl,jml->mk", triangle_tensor, tensor_down)
            return edge, None

        edge, _ = jax.lax.scan(scan_func, left_edge, (boundary_middle_up, boundary_middle_down))

        psi = jnp.einsum("ij,ij->", edge, right_edge)
        return psi


class PEPSOpenExactL4(nn.Module):
    hilbert: HomogeneousHilbert
    """Hilbert space on which the state is defined."""
    bond_dim: int
    Lx: Optional[int] = None
    Ly: Optional[int] = None
    kernel_init: NNInitFunc = normal(stddev=0.01)
    param_dtype: Any = jnp.float64
    log_mode: bool = False

    def setup(self):
        N, d, D = self.hilbert.size, self.hilbert.local_size, self.bond_dim
        self._N, self._d, self._D = N, d, D
        if self.Lx is None and self.Ly is None:
            L = isqrt(N)
            Lx = L
            Ly = L
            self._L = L
            self._Lx = Lx
            self._Ly = Ly

        self.param_dtype_cplx = dtype_complex(self.param_dtype)

        # Left up corner
        self.left_up_corner = self.param("left_up_corner", self.kernel_init, (d, D, D), self.param_dtype)

        # Up border
        self.up_border = self.param("up_border", self.kernel_init, (L - 2, d, D, D, D), self.param_dtype)

        # Right up corner
        self.right_up_corner = self.param("right_up_corner", self.kernel_init, (d, D, D), self.param_dtype)

        # Left border
        self.left_border = self.param("left_border", self.kernel_init, (L - 2, d, D, D, D), self.param_dtype)

        # Right border
        self.right_border = self.param("right_border", self.kernel_init, (L - 2, d, D, D, D), self.param_dtype)

        # Left down corner
        self.left_down_corner = self.param("left_down_corner", self.kernel_init, (d, D, D), self.param_dtype)

        # Down border
        self.down_border = self.param("down_border", self.kernel_init, (L - 2, d, D, D, D), self.param_dtype)

        # Right down corner
        self.right_down_corner = self.param("right_down_corner", self.kernel_init, (d, D, D), self.param_dtype)

        # Grid
        self.grid_tensors = self.param("grid", self.kernel_init, (L - 2, L - 2, d, D, D, D, D), self.param_dtype)

    def __call__(self, x):
        x = jnp.atleast_2d(x)
        x_shape = x.shape
        if x.ndim > 2:
            x = jax.lax.collapse(x, 0, 2)
        qn_x = self.hilbert.states_to_local_indices(x)
        qn_x = qn_x.reshape((-1, self._L, self._L))

        ψ = jax.vmap(self.contract_peps)(qn_x)
        ψ = ψ.reshape(x_shape[:-1])

        if self.log_mode:
            return jnp.log(ψ.astype(self.param_dtype_cplx))
        else:
            return ψ

    def contract_peps(self, qn):
        left_up_corner_selected = self.left_up_corner[qn[0, 0], ...]
        left_down_corner_selected = self.left_down_corner[qn[-1, 0], ...]

        right_up_corner_selected = self.right_up_corner[qn[0, -1], ...]
        right_down_corner_selected = self.right_down_corner[qn[-1, -1], ...]

        left_border_up_selected = self.left_border[0, qn[1, 0], ...]
        left_border_down_selected = self.left_border[-1, qn[-2, 0], ...]

        right_border_up_selected = self.right_border[0, qn[1, -1], ...]
        right_border_down_selected = self.right_border[-1, qn[-2, -1], ...]

        boundary_left_up = jnp.einsum("ijl,mi->jml", left_border_up_selected, left_up_corner_selected)
        boundary_left_down = jnp.einsum("ijl,ml->mji", left_border_down_selected, left_down_corner_selected)

        boundary_right_up = jnp.einsum("ijl,mi->jml", right_border_up_selected, right_up_corner_selected)
        boundary_right_down = jnp.einsum("ijl,ml->mji", right_border_down_selected, right_down_corner_selected)

        boundary_left_up = boundary_left_up.reshape([self._D**2, self._D])
        boundary_left_down = boundary_left_down.reshape([self._D**2, self._D])

        boundary_right_up = boundary_right_up.reshape([self._D**2, self._D])
        boundary_right_down = boundary_right_down.reshape([self._D**2, self._D])

        def select_tensor(tensor, index):
            return tensor[index, ...]

        up_border_selected = jax.vmap(select_tensor)(self.up_border, qn[0, 1:-1])
        down_border_selected = jax.vmap(select_tensor)(self.down_border, qn[-1, 1:-1])

        grid_middle_up_selected = jax.vmap(select_tensor)(self.grid_tensors[0, :], qn[1, 1:-1])
        grid_middle_down_selected = jax.vmap(select_tensor)(self.grid_tensors[-1, :], qn[-2, 1:-1])

        def contract_middle_mpo_mps_tensor_up(mpo_tensor, mps_tensor):
            return jnp.einsum("ijkl,mni->jmknl", mpo_tensor, mps_tensor)

        def contract_middle_mpo_mps_tensor_down(mpo_tensor, mps_tensor):
            return jnp.einsum("ijkl,mnl->mjnki", mpo_tensor, mps_tensor)

        boundary_middle_up = jax.vmap(contract_middle_mpo_mps_tensor_up)(grid_middle_up_selected, up_border_selected)
        boundary_middle_down = jax.vmap(contract_middle_mpo_mps_tensor_down)(grid_middle_down_selected, down_border_selected)

        boundary_middle_up = boundary_middle_up.reshape([self._L - 2, self._D**2, self._D**2, self._D])
        boundary_middle_down = boundary_middle_down.reshape([self._L - 2, self._D**2, self._D**2, self._D])

        left_edge = jnp.einsum("il,jl->ji", boundary_left_up, boundary_left_down)
        right_edge = jnp.einsum("il,jl->ji", boundary_right_up, boundary_right_down)

        @jax.checkpoint
        def scan_func(edge, pair):
            tensor_up, tensor_down = pair
            triangle_tensor = jnp.einsum("ji,ikl->jkl", edge, tensor_up)
            edge = jnp.einsum("jkl,jml->mk", triangle_tensor, tensor_down)
            return edge, None

        edge, _ = jax.lax.scan(scan_func, left_edge, (boundary_middle_up, boundary_middle_down))

        psi = jnp.einsum("ij,ij->", edge, right_edge)
        return psi


class PEPSOpen_dummy(nn.Module):
    hilbert: HomogeneousHilbert
    """Hilbert space on which the state is defined."""
    bond_dim: int
    Lx: Optional[int] = None
    Ly: Optional[int] = None
    kernel_init: NNInitFunc = normal(stddev=0.01)
    param_dtype: Any = jnp.float64
    log_mode: bool = False

    def setup(self):
        N, d, D = self.hilbert.size, self.hilbert.local_size, self.bond_dim
        self._N, self._d, self._D = N, d, D
        if self.Lx is None and self.Ly is None:
            L = isqrt(N)
            Lx = L
            Ly = L
            self._L = L
            self._Lx = Lx
            self._Ly = Ly

        self.param_dtype_cplx = dtype_complex(self.param_dtype)

        # Left up corner
        self.left_up_corner = self.param("left_up_corner", self.kernel_init, (d, D, D), self.param_dtype)

        # Up border
        self.up_border = self.param("up_border", self.kernel_init, (Ly - 2, d, D, D, D), self.param_dtype)

        # Right up corner
        self.right_up_corner = self.param("right_up_corner", self.kernel_init, (d, D, D), self.param_dtype)

        # Left border
        self.left_border = self.param("left_border", self.kernel_init, (Lx - 2, d, D, D, D), self.param_dtype)

        # Right border
        self.right_border = self.param("right_border", self.kernel_init, (Lx - 2, d, D, D, D), self.param_dtype)

        # Left down corner
        self.left_down_corner = self.param("left_down_corner", self.kernel_init, (d, D, D), self.param_dtype)

        # Down border
        self.down_border = self.param("down_border", self.kernel_init, (Ly - 2, d, D, D, D), self.param_dtype)

        # Right down corner
        self.right_down_corner = self.param("right_down_corner", self.kernel_init, (d, D, D), self.param_dtype)

        # Grid
        self.grid_tensors = self.param("grid", self.kernel_init, (Lx - 2, Ly - 2, d, D, D, D, D), self.param_dtype)

    def __call__(self, x):
        x = jnp.atleast_2d(x)
        x_shape = x.shape
        if x.ndim > 2:
            x = jax.lax.collapse(x, 0, 2)
        qn_x = self.hilbert.states_to_local_indices(x)

        ψ = jax.vmap(self.contract_peps)(qn_x)
        ψ = ψ.reshape(x_shape[:-1])

        if self.log_mode:
            return jnp.log(ψ.astype(self.param_dtype_cplx))
        else:
            return ψ

    def contract_peps(self, qn):
        return 0
