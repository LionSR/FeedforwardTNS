from typing import Any, Optional

from flax import linen as nn
import jax
from jax import numpy as jnp

from jax.nn.initializers import normal

from netket.hilbert import HomogeneousHilbert
from netket.utils.types import NNInitFunc
from netket.jax import dtype_complex

from math import isqrt


class PEPDOOpenExact(nn.Module):
    hilbert: HomogeneousHilbert
    bond_dim: int
    kraus_dim: int
    Lx: Optional[int] = None
    Ly: Optional[int] = None
    kernel_init: NNInitFunc = normal(stddev=0.01)
    param_dtype: Any = jnp.float64
    log_mode: bool = False

    def setup(self):
        N, d, D, Χ = self.hilbert.size, self.hilbert.local_size, self.bond_dim, self.kraus_dim
        self._N, self._d, self._D, self._Χ = N, d, D, Χ
        if self.Lx is None and self.Ly is None:
            L = isqrt(N)
            Lx = L
            Ly = L
            self._L = L
            self._Lx = Lx
            self._Ly = Ly

        self.param_dtype_cplx = dtype_complex(self.param_dtype)

        iden_boundary_tensor = jnp.repeat(jnp.eye(D, dtype=self.param_dtype)[jnp.newaxis, :, :], d * Χ, axis=0)
        iden_boundary_tensor = iden_boundary_tensor.reshape(d, D, D, Χ)

        # Left up corner
        self.left_up_corner = self.param("left_up_corner", self.kernel_init, (d, D, D, Χ), self.param_dtype) + iden_boundary_tensor

        # Up border
        self.up_border = self.param("up_border", self.kernel_init, (L - 2, d, D, D, D, Χ), self.param_dtype)

        # Right up corner
        self.right_up_corner = self.param("right_up_corner", self.kernel_init, (d, D, D, Χ), self.param_dtype) + iden_boundary_tensor

        # Left border
        self.left_border = self.param("left_border", self.kernel_init, (L - 2, d, D, D, D, Χ), self.param_dtype)

        # Right border
        self.right_border = self.param("right_border", self.kernel_init, (L - 2, d, D, D, D, Χ), self.param_dtype)

        # Left down corner
        self.left_down_corner = self.param("left_down_corner", self.kernel_init, (d, D, D, Χ), self.param_dtype) + iden_boundary_tensor

        # Down border
        self.down_border = self.param("down_border", self.kernel_init, (L - 2, d, D, D, D, Χ), self.param_dtype)

        # Right down corner
        self.right_down_corner = self.param("right_down_corner", self.kernel_init, (d, D, D, Χ), self.param_dtype) + iden_boundary_tensor

        # Grid
        iden_tensor = jnp.repeat(jnp.eye(D**2, dtype=self.param_dtype)[jnp.newaxis, :, :], (L - 2) * (L - 2) * d * Χ, axis=0)
        iden_tensor = iden_tensor.reshape(L - 2, L - 2, d, D, D, D, D, Χ)

        self.grid_tensors = self.param("grid", self.kernel_init, (L - 2, L - 2, d, D, D, D, D, Χ), self.param_dtype)

    def __call__(self, x):
        x = jnp.atleast_2d(x)
        x_shape = x.shape
        if x.ndim > 2:
            x = jax.lax.collapse(x, 0, 2)
        qn_x = self.hilbert.states_to_local_indices(x)

        qn_r, qn_c = jax.numpy.split(qn_x, 2, axis=-1)

        qn_r = qn_r.reshape(-1, self._L, self._L)
        qn_c = qn_c.reshape(-1, self._L, self._L)

        ρ = jax.vmap(self.contract_pepdo)(qn_r, qn_c)
        ρ = ρ.reshape(x_shape[:-1])

        if self.log_mode:
            return jnp.log(ρ.astype(self.param_dtype_cplx))
        else:
            return ρ

    def contract_pepdo(self, qn_r, qn_c):
        D = self._D
        L = self._L
        Dp0 = D**2

        boundary_left_up = jnp.einsum("ijl,abl->iajb", self.left_up_corner[qn_r[0, 0], ...], self.left_up_corner[qn_c[0, 0], ...])
        boundary_left_down = jnp.einsum("ijl,abl->iajb", self.left_down_corner[qn_r[-1, 0], ...], self.left_down_corner[qn_c[-1, 0], ...])
        # print(f"boundary_left_up.shape = {boundary_left_up.shape}")
        # print(f"boundary_left_down.shape = {boundary_left_down.shape}")

        boundary_right_up = jnp.einsum("ijl,abl->iajb", self.right_up_corner[qn_r[0, -1], ...], self.right_up_corner[qn_c[0, -1], ...])
        boundary_right_down = jnp.einsum("ijl,abl->iajb", self.right_down_corner[qn_r[-1, -1], ...], self.right_down_corner[qn_c[-1, -1], ...])
        # print(f"boundary_right_up.shape = {boundary_right_up.shape}")
        # print(f"boundary_right_down.shape = {boundary_right_down.shape}")

        boundary_left_up = boundary_left_up.reshape((D**2, D**2))
        boundary_right_up = boundary_right_up.reshape((D**2, D**2))
        boundary_left_down = boundary_left_down.reshape((D**2, D**2))
        boundary_right_down = boundary_right_down.reshape((D**2, D**2))

        # print(f"boundary_left_up.shape = {boundary_left_up.shape}")
        # print(f"boundary_right_up.shape = {boundary_right_up.shape}")
        # print(f"boundary_left_down.shape = {boundary_left_down.shape}")
        # print(f"boundary_right_down.shape = {boundary_right_down.shape}")

        def select_and_contract_border_tensor(tensor, index):
            index_r, index_c = index
            tensor_r = tensor[index_r, ...]
            tensor_c = tensor[index_c, ...]
            # print(f"tensor_r.shape = {tensor_r.shape}")
            # print(f"tensor_c.shape = {tensor_c.shape}")
            return jnp.einsum("ijml,abcl->iajbmc", tensor_r, tensor_c)

        boundary_middle_up = jax.vmap(select_and_contract_border_tensor)(self.up_border, (qn_r[0, 1:-1], qn_c[0, 1:-1]))
        # print(f"boundary_middle_up.shape = {boundary_middle_up.shape}")

        boundary_middle_down = jax.vmap(select_and_contract_border_tensor)(self.down_border, (qn_r[-1, 1:-1], qn_c[-1, 1:-1]))
        # print(f"boundary_middle_down.shape = {boundary_middle_down.shape}")

        boundary_middle_up = boundary_middle_up.reshape([-1, D**2, D**2, D**2])
        boundary_middle_down = boundary_middle_down.reshape([-1, D**2, D**2, D**2])
        # print(f"boundary_middle_up.shape = {boundary_middle_up.shape}")
        # print(f"boundary_middle_down.shape = {boundary_middle_down.shape}")

        def select_and_contract_grid_tensor(tensor, index):
            index_r, index_c = index
            tensor_r = tensor[index_r, ...]
            tensor_c = tensor[index_c, ...]
            # print(f"tensor_r.shape = {tensor_r.shape}")
            # print(f"tensor_c.shape = {tensor_c.shape}")
            return jnp.einsum("ijmnl,abcdl->iajbmcnd", tensor_r, tensor_c)

        def contract_middle_mpo_mps_tensor_up(mpo_tensor, mps_tensor):
            # print(f"mpo_tensor.shape = {mpo_tensor.shape}")
            # print(f"mps_tensor.shape = {mps_tensor.shape}")
            return jnp.einsum("ijkl,mni->jmknl", mpo_tensor, mps_tensor)

        def contract_middle_mpo_mps_tensor_down(mpo_tensor, mps_tensor):
            # print(f"mpo_tensor.shape = {mpo_tensor.shape}")
            # print(f"mps_tensor.shape = {mps_tensor.shape}")
            return jnp.einsum("ijkl,mnl->mjnki", mpo_tensor, mps_tensor)

        for idx in range(L // 2 - 1):
            # print(f"\nidx = {idx}")
            # Dp0 = D ** ((idx + 2))
            Dp = D ** (2 * (idx + 2))

            def select_border(border, idx, idx_r, idx_c):
                return jnp.einsum(
                    "ijkl,abcl->iajbkc",
                    border[idx, idx_r, ...],
                    border[idx, idx_c, ...],
                )

            left_border_up_selected = self.select_border(self.left_border, idx, qn_r[idx + 1, 0], qn_c[idx + 1, 0])
            left_border_down_selected = self.select_border(self.left_border, -idx - 1, qn_r[-idx - 2, 0], qn_c[-idx - 2, 0])

            right_border_up_selected = self.select_border(self.right_border, idx, qn_r[idx + 1, -1], qn_c[idx + 1, -1])
            right_border_down_selected = self.select_border(self.right_border, -idx - 1, qn_r[-idx - 2, -1], qn_c[-idx - 2, -1])

            # left_border_up_selected = jnp.einsum(
            #     "ijkl,abcl->iajbkc",
            #     self.left_border[idx, qn_r[idx + 1, 0], ...],
            #     self.left_border[idx, qn_c[idx + 1, 0], ...],
            # )
            # left_border_down_selected = jnp.einsum(
            #     "ijkl,abcl->iajbkc",
            #     self.left_border[-idx - 1, qn_r[-idx - 2, 0], ...],
            #     self.left_border[-idx - 1, qn_c[-idx - 2, 0], ...],
            # )
            # # print(f"left_border_up_selected.shape = {left_border_up_selected.shape}")
            # # print(f"left_border_down_selected.shape = {left_border_down_selected.shape}")

            # right_border_up_selected = jnp.einsum(
            #     "ijkl,abcl->iajbkc",
            #     self.right_border[idx, qn_r[idx + 1, -1], ...],
            #     self.right_border[idx, qn_c[idx + 1, -1], ...],
            # )
            # right_border_down_selected = jnp.einsum(
            #     "ijkl,abcl->iajbkc",
            #     self.right_border[-idx - 1, qn_r[-idx - 2, -1], ...],
            #     self.right_border[-idx - 1, qn_c[-idx - 2, -1], ...],
            # )
            # # print(f"right_border_up_selected.shape = {right_border_up_selected.shape}")
            # # print(f"right_border_down_selected.shape = {right_border_down_selected.shape}")

            left_border_up_selected = left_border_up_selected.reshape((Dp0, Dp0, Dp0))
            left_border_down_selected = left_border_down_selected.reshape((Dp0, Dp0, Dp0))
            right_border_up_selected = right_border_up_selected.reshape((Dp0, Dp0, Dp0))
            right_border_down_selected = right_border_down_selected.reshape((Dp0, Dp0, Dp0))

            boundary_left_up = jnp.einsum("ijl,mi->jml", left_border_up_selected, boundary_left_up)
            boundary_left_down = jnp.einsum("ijl,ml->mji", left_border_down_selected, boundary_left_down)
            # print(f"boundary_left_up.shape = {boundary_left_up.shape}")
            # print(f"boundary_left_down.shape = {boundary_left_down.shape}")

            boundary_right_up = jnp.einsum("ijl,ml->jml", right_border_up_selected, boundary_right_up)
            boundary_right_down = jnp.einsum("ijl,ml->mji", right_border_down_selected, boundary_right_down)
            # print(f"boundary_right_up.shape = {boundary_right_up.shape}")
            # print(f"boundary_right_down.shape = {boundary_right_down.shape}")

            boundary_left_up = boundary_left_up.reshape([Dp, Dp0])
            boundary_left_down = boundary_left_down.reshape([Dp, Dp0])

            boundary_right_up = boundary_right_up.reshape([Dp, Dp0])
            boundary_right_down = boundary_right_down.reshape([Dp, Dp0])

            # print(f"boundary_left_up.shape = {boundary_left_up.shape}")
            # print(f"boundary_left_down.shape = {boundary_left_down.shape}")
            # print(f"boundary_right_up.shape = {boundary_right_up.shape}")
            # print(f"boundary_right_down.shape = {boundary_right_down.shape}")

            grid_middle_up_selected = jax.vmap(select_and_contract_grid_tensor)(self.grid_tensors[idx, :], (qn_r[idx + 1, 1:-1], qn_c[idx + 1, 1:-1]))
            grid_middle_down_selected = jax.vmap(select_and_contract_grid_tensor)(
                self.grid_tensors[-idx - 1, :], (qn_r[-idx - 2, 1:-1], qn_c[-idx - 2, 1:-1])
            )
            # print(f"grid_middle_up_selected.shape = {grid_middle_up_selected.shape}")
            # print(f"grid_middle_down_selected.shape = {grid_middle_down_selected.shape}")

            grid_middle_up_selected = grid_middle_up_selected.reshape([-1, Dp0, Dp0, Dp0, Dp0])
            grid_middle_down_selected = grid_middle_down_selected.reshape([-1, Dp0, Dp0, Dp0, Dp0])

            # print(f"grid_middle_up_selected.shape = {grid_middle_up_selected.shape}")
            # print(f"grid_middle_down_selected.shape = {grid_middle_down_selected.shape}")

            boundary_middle_up = jax.vmap(contract_middle_mpo_mps_tensor_up)(grid_middle_up_selected, boundary_middle_up)
            boundary_middle_down = jax.vmap(contract_middle_mpo_mps_tensor_down)(grid_middle_down_selected, boundary_middle_down)
            # print(f"boundary_middle_up.shape = {boundary_middle_up.shape}")
            # print(f"boundary_middle_down.shape = {boundary_middle_down.shape}")

            boundary_middle_up = boundary_middle_up.reshape([L - 2, Dp, Dp, Dp0])
            boundary_middle_down = boundary_middle_down.reshape([L - 2, Dp, Dp, Dp0])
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

        rho = jnp.einsum("ij,ij->", edge, right_edge)
        return rho


class PEPDOOpenExactL4(nn.Module):
    hilbert: HomogeneousHilbert
    bond_dim: int
    kraus_dim: int
    Lx: Optional[int] = None
    Ly: Optional[int] = None
    kernel_init: NNInitFunc = normal(stddev=0.01)
    param_dtype: Any = jnp.float64
    log_mode: bool = False

    def setup(self):
        N, d, D, Χ = self.hilbert.size, self.hilbert.local_size, self.bond_dim, self.kraus_dim
        self._N, self._d, self._D, self._Χ = N, d, D, Χ
        if self.Lx is None and self.Ly is None:
            L = isqrt(N)
            Lx = L
            Ly = L
            self._L = L
            self._Lx = Lx
            self._Ly = Ly

        self.param_dtype_cplx = dtype_complex(self.param_dtype)

        iden_boundary_tensor = jnp.repeat(jnp.eye(D, dtype=self.param_dtype)[jnp.newaxis, :, :], d * Χ, axis=0)
        iden_boundary_tensor = iden_boundary_tensor.reshape(d, D, D, Χ)

        # Left up corner
        self.left_up_corner = self.param("left_up_corner", self.kernel_init, (d, D, D, Χ), self.param_dtype) + iden_boundary_tensor

        # Up border
        self.up_border = self.param("up_border", self.kernel_init, (L - 2, d, D, D, D, Χ), self.param_dtype)

        # Right up corner
        self.right_up_corner = self.param("right_up_corner", self.kernel_init, (d, D, D, Χ), self.param_dtype) + iden_boundary_tensor

        # Left border
        self.left_border = self.param("left_border", self.kernel_init, (L - 2, d, D, D, D, Χ), self.param_dtype)

        # Right border
        self.right_border = self.param("right_border", self.kernel_init, (L - 2, d, D, D, D, Χ), self.param_dtype)

        # Left down corner
        self.left_down_corner = self.param("left_down_corner", self.kernel_init, (d, D, D, Χ), self.param_dtype) + iden_boundary_tensor

        # Down border
        self.down_border = self.param("down_border", self.kernel_init, (L - 2, d, D, D, D, Χ), self.param_dtype)

        # Right down corner
        self.right_down_corner = self.param("right_down_corner", self.kernel_init, (d, D, D, Χ), self.param_dtype) + iden_boundary_tensor

        # Grid
        iden_tensor = jnp.repeat(jnp.eye(D**2, dtype=self.param_dtype)[jnp.newaxis, :, :], (L - 2) * (L - 2) * d * Χ, axis=0)
        iden_tensor = iden_tensor.reshape(L - 2, L - 2, d, D, D, D, D, Χ)

        self.grid_tensors = self.param("grid", self.kernel_init, (L - 2, L - 2, d, D, D, D, D, Χ), self.param_dtype)

    def __call__(self, x):
        x = jnp.atleast_2d(x)
        x_shape = x.shape
        if x.ndim > 2:
            x = jax.lax.collapse(x, 0, 2)
        qn_x = self.hilbert.states_to_local_indices(x)

        qn_r, qn_c = jax.numpy.split(qn_x, 2, axis=-1)

        qn_r = qn_r.reshape(-1, self._L, self._L)
        qn_c = qn_c.reshape(-1, self._L, self._L)

        ρ = jax.vmap(self.contract_pepdo)(qn_r, qn_c)
        ρ = ρ.reshape(x_shape[:-1])

        if self.log_mode:
            return jnp.log(ρ.astype(self.param_dtype_cplx))
        else:
            return ρ

    def contract_pepdo(self, qn_r, qn_c):
        D = self._D

        left_up_corner_selected = jnp.einsum("ijl,abl->iajb", self.left_up_corner[qn_r[0, 0], ...], jnp.conj(self.left_up_corner[qn_c[0, 0], ...]))
        left_down_corner_selected = jnp.einsum(
            "ijl,abl->iajb", self.left_down_corner[qn_r[-1, 0], ...], jnp.conj(self.left_down_corner[qn_c[-1, 0], ...])
        )

        right_up_corner_selected = jnp.einsum(
            "ijl,abl->iajb", self.right_up_corner[qn_r[0, -1], ...], jnp.conj(self.right_up_corner[qn_c[0, -1], ...])
        )
        right_down_corner_selected = jnp.einsum(
            "ijl,abl->iajb", self.right_down_corner[qn_r[-1, -1], ...], jnp.conj(self.right_down_corner[qn_c[-1, -1], ...])
        )

        left_up_corner_selected = left_up_corner_selected.reshape((D**2, D**2))
        left_down_corner_selected = left_down_corner_selected.reshape((D**2, D**2))

        right_up_corner_selected = right_up_corner_selected.reshape((D**2, D**2))
        right_down_corner_selected = right_down_corner_selected.reshape((D**2, D**2))

        left_border_up_selected = jnp.einsum(
            "ijkl,abcl->iajbkc", self.left_border[0, qn_r[1, 0], ...], jnp.conj(self.left_border[0, qn_c[1, 0], ...])
        )
        left_border_down_selected = jnp.einsum(
            "ijkl,abcl->iajbkc", self.left_border[-1, qn_r[-2, 0], ...], jnp.conj(self.left_border[-1, qn_c[-2, 0], ...])
        )

        right_border_up_selected = jnp.einsum(
            "ijkl,abcl->iajbkc", self.right_border[0, qn_r[1, -1], ...], jnp.conj(self.right_border[0, qn_c[1, -1], ...])
        )
        right_border_down_selected = jnp.einsum(
            "ijkl,abcl->iajbkc", self.right_border[-1, qn_r[-2, -1], ...], jnp.conj(self.right_border[-1, qn_c[-2, -1], ...])
        )

        left_border_up_selected = left_border_up_selected.reshape((D**2, D**2, D**2))
        left_border_down_selected = left_border_down_selected.reshape((D**2, D**2, D**2))
        right_border_up_selected = right_border_up_selected.reshape((D**2, D**2, D**2))
        right_border_down_selected = right_border_down_selected.reshape((D**2, D**2, D**2))

        boundary_left_up = jnp.einsum("ijl,mi->jml", left_border_up_selected, left_up_corner_selected)
        boundary_right_up = jnp.einsum("ijl,ml->mji", right_border_up_selected, right_up_corner_selected)

        boundary_left_down = jnp.einsum("ijl,mi->jml", left_border_down_selected, left_down_corner_selected)
        boundary_right_down = jnp.einsum("ijl,ml->mji", right_border_down_selected, right_down_corner_selected)

        boundary_left_up = boundary_left_up.reshape([D**4, D**2])
        boundary_left_down = boundary_left_down.reshape([D**4, D**2])
        boundary_right_up = boundary_right_up.reshape([D**4, D**2])
        boundary_right_down = boundary_right_down.reshape([D**4, D**2])

        @jax.checkpoint
        def select_and_contract_border_tensor(tensor, index):
            index_r, index_c = index
            tensor_r = tensor[index_r, ...]
            tensor_c = jnp.conj(tensor[index_c, ...])
            return jnp.einsum("ijkl,abcl->iajbkc", tensor_r, tensor_c)

        up_border_selected = jax.vmap(select_and_contract_border_tensor)(self.up_border, (qn_r[0, 1:-1], qn_c[0, 1:-1]))
        down_border_selected = jax.vmap(select_and_contract_border_tensor)(self.down_border, (qn_r[-1, 1:-1], qn_c[-1, 1:-1]))

        up_border_selected = up_border_selected.reshape([-1, D**2, D**2, D**2])
        down_border_selected = down_border_selected.reshape([-1, D**2, D**2, D**2])

        @jax.checkpoint
        def select_and_contract_grid_tensor(tensor, index):
            index_r, index_c = index
            tensor_r = tensor[index_r, ...]
            tensor_c = jnp.conj(tensor[index_c, ...])
            return jnp.einsum("ijmnl,abcdl->iajbmcnd", tensor_r, tensor_c)

        grid_middle_up_selected = jax.vmap(select_and_contract_grid_tensor)(self.grid_tensors[0, :], (qn_r[1, 1:-1], qn_c[1, 1:-1]))
        grid_middle_down_selected = jax.vmap(select_and_contract_grid_tensor)(self.grid_tensors[-1, :], (qn_r[-2, 1:-1], qn_c[-2, 1:-1]))

        grid_middle_up_selected = grid_middle_up_selected.reshape([-1, D**2, D**2, D**2, D**2])
        grid_middle_down_selected = grid_middle_down_selected.reshape([-1, D**2, D**2, D**2, D**2])

        @jax.checkpoint
        def contract_middle_mpo_mps_tensor_up(mpo_tensor, mps_tensor):
            return jnp.einsum("ijkl,mni->jmknl", mpo_tensor, mps_tensor)

        @jax.checkpoint
        def contract_middle_mpo_mps_tensor_down(mpo_tensor, mps_tensor):
            return jnp.einsum("ijkl,mnl->mjnki", mpo_tensor, mps_tensor)

        boundary_middle_up = jax.vmap(contract_middle_mpo_mps_tensor_up)(grid_middle_up_selected, up_border_selected)
        boundary_middle_down = jax.vmap(contract_middle_mpo_mps_tensor_down)(grid_middle_down_selected, down_border_selected)

        boundary_middle_up = boundary_middle_up.reshape([self._L - 2, D**4, D**4, D**2])
        boundary_middle_down = boundary_middle_down.reshape([self._L - 2, D**4, D**4, D**2])

        left_edge = jnp.einsum("il,jl->ji", boundary_left_up, boundary_left_down)
        right_edge = jnp.einsum("il,jl->ji", boundary_right_up, boundary_right_down)

        @jax.checkpoint
        def scan_func(edge, pair):
            tensor_up, tensor_down = pair
            triangle_tensor = jnp.einsum("ji,ikl->jkl", edge, tensor_up)
            edge = jnp.einsum("jkl,jml->mk", triangle_tensor, tensor_down)
            return edge, None

        edge, _ = jax.lax.scan(scan_func, left_edge, (boundary_middle_up, boundary_middle_down))

        rho = jnp.einsum("ij,ij->", edge, right_edge)
        return rho
