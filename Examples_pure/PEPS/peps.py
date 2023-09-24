import jax
from jax import numpy as jnp

from svd_safe import tensor_svd, tensor_svd_truncated_static

# from svd_safe_eigh import tensor_svd as tensor_svd_eigh, tensor_svd_truncated_static as tensor_svd_truncated_static_eigh
from svd_eigh_safe import tensor_svd as tensor_svd_eigh, tensor_svd_truncated_static as tensor_svd_truncated_static_eigh

from peps_abstract import AbstractPEPSOpen


DEFAULT_EPS = 1e-12


def select_tensor(tensor, index):
    return tensor[index, ...]


class PEPSOpenSVDTwo(AbstractPEPSOpen):
    Dmax: int = 4

    def contract_peps(self, qn):
        D = self._D
        Dmax = self.Dmax

        boundary_left_up = self.left_up_corner[qn[0, 0], ...]
        boundary_left_dn = self.left_dn_corner[qn[-1, 0], ...]
        boundary_right_up = self.right_up_corner[qn[0, -1], ...]
        boundary_right_dn = self.right_dn_corner[qn[-1, -1], ...]

        boundary_left_up2 = self.up_border[0, qn[0, 1], ...]
        boundary_left_dn2 = self.down_border[0, qn[-1, 1], ...]
        boundary_right_up2 = self.up_border[-1, qn[0, -2], ...]
        boundary_right_dn2 = self.down_border[-1, qn[-1, -2], ...]

        boundary_middle_up = jax.vmap(select_tensor)(self.up_border[1:-1, ...], qn[0, 2:-2])
        boundary_middle_dn = jax.vmap(select_tensor)(self.down_border[1:-1, ...], qn[-1, 2:-2])

        def contract_corner_tensors(border_selected, boundary):
            boundary = jnp.einsum("ml,lio->mio", boundary, border_selected)
            boundary = boundary.reshape([-1, D])
            return boundary

        def contract_middle_mpo_mps_tensor(mpo_tensor, mps_tensor):
            contracted = jnp.einsum("lijk,mnl->minjk", mpo_tensor, mps_tensor)
            contracted_shape = contracted.shape
            contracted = contracted.reshape([contracted_shape[0] * contracted_shape[1], contracted_shape[2] * contracted_shape[3], -1])
            return contracted

        def contract_middle_mpo_mps(mpo_middle, mps_middle):
            contracted = jnp.einsum("blijk,bmnl->bminjk", mpo_middle, mps_middle)
            contracted_shape = contracted.shape
            D = contracted_shape[-1]
            contracted = contracted.reshape([-1, contracted_shape[1] * contracted_shape[2], contracted_shape[3] * contracted_shape[4], D])
            return contracted

        def contract_left_corner(boundary_tensor1, boundary_tensor2):
            boundary_two = jnp.einsum("mo,mnk->onk", boundary_tensor1, boundary_tensor2)
            # U, S, boundary2 = tensor_svd(boundary_two, [0], [1, 2])
            U, S, boundary2 = tensor_svd_eigh(boundary_two, [0], [1, 2])
            boundary1 = jnp.einsum("om,m->mo", U, S)
            return boundary1, boundary2

        def contract_right_corner(boundary_tensor1, boundary_tensor2):
            boundary_two = jnp.einsum("mo,nmk->onk", boundary_tensor1, boundary_tensor2)
            U, S, boundary2 = tensor_svd_eigh(boundary_two, [0], [1, 2])
            # U, S, boundary2 = tensor_svd(boundary_two, [0], [1, 2])
            boundary1 = jnp.einsum("om,m->mo", U, S)
            boundary2 = jnp.swapaxes(boundary2, 0, 1)
            return boundary1, boundary2

        def contract_and_truncate_left_corner_two(boundary_tensor1, boundary_tensor2):
            boundary_two = jnp.einsum("mio,ijk->mojk", boundary_tensor1, boundary_tensor2)
            U, S, boundary2_truncated = tensor_svd_truncated_static_eigh(boundary_two, [0, 1], [2, 3], Dmax)
            # U, S, boundary2_truncated = tensor_svd_truncated_static(boundary_two, [0, 1], [2, 3], Dmax)
            boundary1_truncated = jnp.einsum("moi,i->mio", U, S)
            return boundary1_truncated, boundary2_truncated

        def contract_and_truncate_right_corner_two(boundary_tensor1, boundary_tensor2):
            boundary_two = jnp.einsum("ijk,mio->jkmo", boundary_tensor1, boundary_tensor2)
            U, S, boundary2_truncated = tensor_svd_truncated_static_eigh(boundary_two, [0, 1], [2, 3], Dmax)
            # U, S, boundary2_truncated = tensor_svd_truncated_static(boundary_two, [0, 1], [2, 3], Dmax)

            boundary1_truncated = jnp.einsum("jki->ijk", U)
            boundary2_truncated = jnp.einsum("imo,i->mio", boundary2_truncated, S)
            # U, S, boundary2_truncated = tensor_svd_truncated_static(boundary_two, [2, 3], [0, 1], Dmax)
            # boundary1_truncated = jnp.einsum("jki,i->ijk", U, S)
            # boundary2_truncated = jnp.swapaxes(boundary2_truncated, 0, 1)
            return boundary1_truncated, boundary2_truncated

        @jax.checkpoint
        def scan_fn(carry, inputs):
            carry_two = jnp.einsum("mio,ijk->mojk", carry, inputs)
            # U_carry, S_carry, carry_next_truncated = tensor_svd_truncated_static(carry_two, [0, 1], [2, 3], Dmax)
            U_carry, S_carry, carry_next_truncated = tensor_svd_truncated_static_eigh(carry_two, [0, 1], [2, 3], Dmax)

            carry_truncated = jnp.einsum("moi,i->mio", U_carry, S_carry)
            # print(f"carry_truncated.shape = {carry_truncated.shape}")
            return carry_next_truncated, carry_truncated

        for idx in range(self._L // 2 - 1):
            # print(f"\nidx = {idx}")
            idx_up, idx_dn = idx, -idx - 1

            left_border_up_selected = self.left_border[idx_up, qn[idx_up + 1, 0], ...]
            left_border_dn_selected = self.left_border[idx_dn, qn[idx_dn - 1, 0], ...]
            right_border_up_selected = self.right_border[idx_up, qn[idx_up + 1, -1], ...]
            right_border_dn_selected = self.right_border[idx_dn, qn[idx_dn - 1, -1], ...]

            boundary_left_up = contract_corner_tensors(left_border_up_selected, boundary_left_up)
            boundary_left_dn = contract_corner_tensors(left_border_dn_selected, boundary_left_dn)
            boundary_right_up = contract_corner_tensors(right_border_up_selected, boundary_right_up)
            boundary_right_dn = contract_corner_tensors(right_border_dn_selected, boundary_right_dn)

            left_border_up2_selected = select_tensor(self.grid[idx_up, 0, ...], qn[idx_up + 1, 1])
            left_border_dn2_selected = select_tensor(self.grid[idx_dn, 0, ...], qn[idx_dn - 1, 1])
            right_border_up2_selected = select_tensor(self.grid[idx_up, -1, ...], qn[idx_up + 1, -2])
            right_border_dn2_selected = select_tensor(self.grid[idx_dn, -1, ...], qn[idx_dn - 1, -2])

            boundary_left_up2 = contract_middle_mpo_mps_tensor(left_border_up2_selected, boundary_left_up2)
            boundary_left_dn2 = contract_middle_mpo_mps_tensor(left_border_dn2_selected, boundary_left_dn2)
            boundary_right_up2 = contract_middle_mpo_mps_tensor(right_border_up2_selected, boundary_right_up2)
            boundary_right_dn2 = contract_middle_mpo_mps_tensor(right_border_dn2_selected, boundary_right_dn2)

            grid_middle_up_selected = jax.vmap(select_tensor)(self.grid[idx_up, 1:-1], qn[idx_up + 1, 2:-2])
            grid_middle_dn_selected = jax.vmap(select_tensor)(self.grid[idx_dn, 1:-1], qn[idx_dn - 1, 2:-2])

            boundary_middle_up_tensors = contract_middle_mpo_mps(grid_middle_up_selected, boundary_middle_up)
            boundary_middle_dn_tensors = contract_middle_mpo_mps(grid_middle_dn_selected, boundary_middle_dn)

            boundary_left_up3 = boundary_middle_up_tensors[0, ...]
            boundary_left_dn3 = boundary_middle_dn_tensors[0, ...]

            boundary_left_up, boundary_left_up2 = contract_left_corner(boundary_left_up, boundary_left_up2)
            boundary_left_dn, boundary_left_dn2 = contract_left_corner(boundary_left_dn, boundary_left_dn2)
            boundary_left_up2, boundary_left_up3 = contract_and_truncate_left_corner_two(boundary_left_up2, boundary_left_up3)
            boundary_left_dn2, boundary_left_dn3 = contract_and_truncate_left_corner_two(boundary_left_dn2, boundary_left_dn3)

            carry_end_up, boundary_middle_up_shifted = jax.lax.scan(scan_fn, boundary_left_up3, boundary_middle_up_tensors[1:, ...])
            carry_end_dn, boundary_middle_dn_shifted = jax.lax.scan(scan_fn, boundary_left_dn3, boundary_middle_dn_tensors[1:, ...])

            boundary_right_up2, boundary_right_up3 = contract_and_truncate_right_corner_two(boundary_right_up2, carry_end_up)
            boundary_right_dn2, boundary_right_dn3 = contract_and_truncate_right_corner_two(boundary_right_dn2, carry_end_dn)

            boundary_right_up, boundary_right_up2 = contract_right_corner(boundary_right_up, boundary_right_up2)
            boundary_right_dn, boundary_right_dn2 = contract_right_corner(boundary_right_dn, boundary_right_dn2)

            boundary_right_up3 = jnp.expand_dims(boundary_right_up3, axis=0)
            boundary_right_dn3 = jnp.expand_dims(boundary_right_dn3, axis=0)
            boundary_middle_up = jnp.concatenate([boundary_middle_up_shifted, boundary_right_up3], axis=0)
            boundary_middle_dn = jnp.concatenate([boundary_middle_dn_shifted, boundary_right_dn3], axis=0)

        left_edge = jnp.einsum("ml,il->mi", boundary_left_dn, boundary_left_up)
        right_edge = jnp.einsum("ml,il->mi", boundary_right_dn, boundary_right_up)

        triangle_tensor_left = jnp.einsum("mi,ijl->mjl", left_edge, boundary_left_up2)
        left_edge = jnp.einsum("mjl,mnl->nj", triangle_tensor_left, boundary_left_dn2)
        triangle_tensor_right = jnp.einsum("mi,jil->mjl", right_edge, boundary_right_up2)
        right_edge = jnp.einsum("mjl,nml->nj", triangle_tensor_right, boundary_right_dn2)

        @jax.checkpoint
        def scan_func(edge, pair):
            tensor_up, tensor_dn = pair
            triangle_tensor = jnp.einsum("mi,ijl->mjl", edge, tensor_up)
            edge = jnp.einsum("mjl,mnl->nj", triangle_tensor, tensor_dn)
            return edge, None

        edge, _ = jax.lax.scan(scan_func, left_edge, (boundary_middle_up, boundary_middle_dn))

        psi = jnp.einsum("mi,mi->", edge, right_edge)
        return psi


class PEPSOpenSVDEigh(AbstractPEPSOpen):
    Dmax: int = 4

    def contract_peps(self, qn):
        D = self._D
        Dmax = self.Dmax

        boundary_left_up = self.left_up_corner[qn[0, 0], ...]
        boundary_left_dn = self.left_dn_corner[qn[-1, 0], ...]
        boundary_right_up = self.right_up_corner[qn[0, -1], ...]
        boundary_right_dn = self.right_dn_corner[qn[-1, -1], ...]

        def contract_corner_tensors(border_selected, boundary):
            boundary = jnp.einsum("lio,ml->mio", border_selected, boundary)
            boundary = boundary.reshape([-1, D])
            return boundary

        def contract_middle_mpo_mps(mpo_middle, mps_middle):
            contracted = jnp.einsum("blijk,bmnl->bminjk", mpo_middle, mps_middle)
            contracted_shape = contracted.shape
            D = contracted_shape[-1]
            contracted = contracted.reshape([-1, contracted_shape[1] * contracted_shape[2], contracted_shape[3] * contracted_shape[4], D])
            return contracted

        boundary_middle_up = jax.vmap(select_tensor)(self.up_border, qn[0, 1:-1])
        boundary_middle_dn = jax.vmap(select_tensor)(self.down_border, qn[-1, 1:-1])

        def contract_and_pad_left_corner(boundary_tensor1, boundary_tensor2):
            Dp = boundary_tensor2.shape[1]
            boundary_two = jnp.einsum("mo,mnk->onk", boundary_tensor1, boundary_tensor2)
            U, S, Vh = tensor_svd_eigh(boundary_two, [0], [1, 2])
            boundary1_nopad = jnp.einsum("om,m->mo", U, S)
            boundary1_padded = jnp.zeros((Dmax, D), dtype=self.param_dtype)
            boundary1_padded = jax.lax.dynamic_update_slice(boundary1_padded, boundary1_nopad, (0, 0))
            boundary2_padded = jnp.zeros((Dmax, Dp, D), dtype=self.param_dtype)
            boundary2_padded = jax.lax.dynamic_update_slice(boundary2_padded, Vh, (0, 0, 0))
            return boundary1_padded, boundary2_padded

        def contract_and_pad_right_corner(carry_end, boundary):
            boundary_two = jnp.einsum("mo,nmk->onk", boundary, carry_end)
            U, S, Vh = tensor_svd_eigh(boundary_two, [0], [1, 2])
            boundary_nopad = jnp.einsum("om,m->mo", U, S)
            boundary_padded = jnp.zeros((Dmax, D), dtype=self.param_dtype)
            boundary_padded = jax.lax.dynamic_update_slice(boundary_padded, boundary_nopad, (0, 0))
            boundary2 = jnp.swapaxes(Vh, 0, 1)
            boundary2_padded = jnp.zeros((Dmax, Dmax, D), dtype=self.param_dtype)
            boundary2_padded = jax.lax.dynamic_update_slice(boundary2_padded, boundary2, (0, 0, 0))
            return boundary_padded, boundary2_padded

        @jax.checkpoint
        def scan_fn(carry, inputs):
            carry_next = inputs
            carry_two = jnp.einsum("mio,ijk->mojk", carry, carry_next)
            U_carry, S_carry, carry_next_truncated = tensor_svd_truncated_static_eigh(carry_two, [0, 1], [2, 3], Dmax)
            carry_truncated = jnp.einsum("moi,i->mio", U_carry, S_carry)
            # print(f"carry_truncated.shape = {carry_truncated.shape}")
            return carry_next_truncated, carry_truncated

        for idx in range(self._L // 2 - 1):
            idx_up, idx_dn = idx, -idx - 1
            left_border_up_selected = self.left_border[idx_up, qn[idx_up + 1, 0], ...]
            left_border_dn_selected = self.left_border[idx_dn, qn[idx_dn - 1, 0], ...]
            right_border_up_selected = self.right_border[idx_up, qn[idx_up + 1, -1], ...]
            right_border_dn_selected = self.right_border[idx_dn, qn[idx_dn - 1, -1], ...]

            boundary_left_up = contract_corner_tensors(left_border_up_selected, boundary_left_up)
            boundary_left_dn = contract_corner_tensors(left_border_dn_selected, boundary_left_dn)
            boundary_right_up = contract_corner_tensors(right_border_up_selected, boundary_right_up)
            boundary_right_dn = contract_corner_tensors(right_border_dn_selected, boundary_right_dn)

            grid_middle_up_selected = jax.vmap(select_tensor)(self.grid[idx_up, ...], qn[idx_up + 1, 1:-1])
            grid_middle_dn_selected = jax.vmap(select_tensor)(self.grid[idx_dn, ...], qn[idx_dn - 1, 1:-1])

            boundary_middle_up_tensors = contract_middle_mpo_mps(grid_middle_up_selected, boundary_middle_up)
            boundary_middle_dn_tensors = contract_middle_mpo_mps(grid_middle_dn_selected, boundary_middle_dn)

            boundary_left_up2 = boundary_middle_up_tensors[0, ...]
            boundary_left_dn2 = boundary_middle_dn_tensors[0, ...]

            boundary_left_up, boundary_left_up2_padded = contract_and_pad_left_corner(boundary_left_up, boundary_left_up2)
            boundary_left_dn, boundary_left_dn2_padded = contract_and_pad_left_corner(boundary_left_dn, boundary_left_dn2)

            carry_end_up, boundary_middle_up_shifted = jax.lax.scan(scan_fn, boundary_left_up2_padded, boundary_middle_up_tensors[1:, ...])
            carry_end_dn, boundary_middle_dn_shifted = jax.lax.scan(scan_fn, boundary_left_dn2_padded, boundary_middle_dn_tensors[1:, ...])

            boundary_right_up, boundary_right_up2_padded = contract_and_pad_right_corner(carry_end_up, boundary_right_up)
            boundary_right_dn, boundary_right_dn2_padded = contract_and_pad_right_corner(carry_end_dn, boundary_right_dn)

            boundary_right_up2_padded = jnp.expand_dims(boundary_right_up2_padded, axis=0)
            boundary_right_dn2_padded = jnp.expand_dims(boundary_right_dn2_padded, axis=0)
            boundary_middle_up = jnp.concatenate([boundary_middle_up_shifted, boundary_right_up2_padded], axis=0)
            boundary_middle_dn = jnp.concatenate([boundary_middle_dn_shifted, boundary_right_dn2_padded], axis=0)

        left_edge = jnp.einsum("ml,il->mi", boundary_left_dn, boundary_left_up)
        right_edge = jnp.einsum("ml,il->mi", boundary_right_dn, boundary_right_up)

        @jax.checkpoint
        def scan_func(edge, pair):
            tensor_up, tensor_dn = pair
            triangle_tensor = jnp.einsum("mi,ijl->mjl", edge, tensor_up)
            edge = jnp.einsum("mjl,mnl->nj", triangle_tensor, tensor_dn)
            return edge, None

        edge, _ = jax.lax.scan(scan_func, left_edge, (boundary_middle_up, boundary_middle_dn))

        psi = jnp.einsum("mi,mi->", edge, right_edge)
        return psi


class PEPSOpenSVD(AbstractPEPSOpen):
    Dmax: int = 4

    def contract_peps(self, qn):
        D = self._D
        Dmax = self.Dmax

        boundary_left_up = self.left_up_corner[qn[0, 0], ...]
        boundary_left_dn = self.left_dn_corner[qn[-1, 0], ...]
        boundary_right_up = self.right_up_corner[qn[0, -1], ...]
        boundary_right_dn = self.right_dn_corner[qn[-1, -1], ...]

        def contract_corner_tensors(border_selected, boundary):
            boundary = jnp.einsum("lio,ml->mio", border_selected, boundary)
            boundary = boundary.reshape([-1, D])
            return boundary

        def contract_middle_mpo_mps(mpo_middle, mps_middle):
            contracted = jnp.einsum("blijk,bmnl->bminjk", mpo_middle, mps_middle)
            contracted_shape = contracted.shape
            D = contracted_shape[-1]
            contracted = contracted.reshape([-1, contracted_shape[1] * contracted_shape[2], contracted_shape[3] * contracted_shape[4], D])
            return contracted

        boundary_middle_up = jax.vmap(select_tensor)(self.up_border, qn[0, 1:-1])
        boundary_middle_dn = jax.vmap(select_tensor)(self.down_border, qn[-1, 1:-1])

        def contract_and_pad_left_corner(boundary_tensor1, boundary_tensor2):
            Dp = boundary_tensor2.shape[1]
            boundary_two = jnp.einsum("mo,mnk->onk", boundary_tensor1, boundary_tensor2)
            U, S, Vh = tensor_svd(boundary_two, [0], [1, 2])
            boundary1_nopad = jnp.einsum("om,m->mo", U, S)
            boundary1_padded = jnp.zeros((Dmax, D), dtype=self.param_dtype)
            boundary1_padded = jax.lax.dynamic_update_slice(boundary1_padded, boundary1_nopad, (0, 0))
            boundary2_padded = jnp.zeros((Dmax, Dp, D), dtype=self.param_dtype)
            boundary2_padded = jax.lax.dynamic_update_slice(boundary2_padded, Vh, (0, 0, 0))
            return boundary1_padded, boundary2_padded

        def contract_and_pad_right_corner(carry_end, boundary):
            boundary_two = jnp.einsum("mo,nmk->onk", boundary, carry_end)
            U, S, Vh = tensor_svd(boundary_two, [0], [1, 2])
            boundary_nopad = jnp.einsum("om,m->mo", U, S)
            boundary_padded = jnp.zeros((Dmax, D), dtype=self.param_dtype)
            boundary_padded = jax.lax.dynamic_update_slice(boundary_padded, boundary_nopad, (0, 0))
            boundary2 = jnp.swapaxes(Vh, 0, 1)
            boundary2_padded = jnp.zeros((Dmax, Dmax, D), dtype=self.param_dtype)
            boundary2_padded = jax.lax.dynamic_update_slice(boundary2_padded, boundary2, (0, 0, 0))
            return boundary_padded, boundary2_padded

        @jax.checkpoint
        def scan_fn(carry, inputs):
            carry_next = inputs
            carry_two = jnp.einsum("mio,ijk->mojk", carry, carry_next)
            U_carry, S_carry, carry_next_truncated = tensor_svd_truncated_static(carry_two, [0, 1], [2, 3], Dmax)
            carry_truncated = jnp.einsum("moi,i->mio", U_carry, S_carry)
            # print(f"carry_truncated.shape = {carry_truncated.shape}")
            return carry_next_truncated, carry_truncated

        for idx in range(self._L // 2 - 1):
            # print(f"\nidx = {idx}")
            idx_up, idx_dn = idx, -idx - 1
            left_border_up_selected = self.left_border[idx_up, qn[idx_up + 1, 0], ...]
            left_border_dn_selected = self.left_border[idx_dn, qn[idx_dn - 1, 0], ...]
            right_border_up_selected = self.right_border[idx_up, qn[idx_up + 1, -1], ...]
            right_border_dn_selected = self.right_border[idx_dn, qn[idx_dn - 1, -1], ...]

            boundary_left_up = contract_corner_tensors(left_border_up_selected, boundary_left_up)
            boundary_left_dn = contract_corner_tensors(left_border_dn_selected, boundary_left_dn)
            boundary_right_up = contract_corner_tensors(right_border_up_selected, boundary_right_up)
            boundary_right_dn = contract_corner_tensors(right_border_dn_selected, boundary_right_dn)

            grid_middle_up_selected = jax.vmap(select_tensor)(self.grid[idx_up, ...], qn[idx_up + 1, 1:-1])
            grid_middle_dn_selected = jax.vmap(select_tensor)(self.grid[idx_dn, ...], qn[idx_dn - 1, 1:-1])

            boundary_middle_up_tensors = contract_middle_mpo_mps(grid_middle_up_selected, boundary_middle_up)
            boundary_middle_dn_tensors = contract_middle_mpo_mps(grid_middle_dn_selected, boundary_middle_dn)

            boundary_left_up2 = boundary_middle_up_tensors[0, ...]
            boundary_left_dn2 = boundary_middle_dn_tensors[0, ...]

            boundary_left_up, boundary_left_up2_padded = contract_and_pad_left_corner(boundary_left_up, boundary_left_up2)
            boundary_left_dn, boundary_left_dn2_padded = contract_and_pad_left_corner(boundary_left_dn, boundary_left_dn2)

            carry_end_up, boundary_middle_up_shifted = jax.lax.scan(scan_fn, boundary_left_up2_padded, boundary_middle_up_tensors[1:, ...])
            carry_end_dn, boundary_middle_dn_shifted = jax.lax.scan(scan_fn, boundary_left_dn2_padded, boundary_middle_dn_tensors[1:, ...])

            boundary_right_up, boundary_right_up2_padded = contract_and_pad_right_corner(carry_end_up, boundary_right_up)
            boundary_right_dn, boundary_right_dn2_padded = contract_and_pad_right_corner(carry_end_dn, boundary_right_dn)

            boundary_right_up2_padded = jnp.expand_dims(boundary_right_up2_padded, axis=0)
            boundary_right_dn2_padded = jnp.expand_dims(boundary_right_dn2_padded, axis=0)
            boundary_middle_up = jnp.concatenate([boundary_middle_up_shifted, boundary_right_up2_padded], axis=0)
            boundary_middle_dn = jnp.concatenate([boundary_middle_dn_shifted, boundary_right_dn2_padded], axis=0)

        left_edge = jnp.einsum("ml,il->mi", boundary_left_dn, boundary_left_up)
        right_edge = jnp.einsum("ml,il->mi", boundary_right_dn, boundary_right_up)

        @jax.checkpoint
        def scan_func(edge, pair):
            tensor_up, tensor_dn = pair
            triangle_tensor = jnp.einsum("mi,ijl->mjl", edge, tensor_up)
            edge = jnp.einsum("mjl,mnl->nj", triangle_tensor, tensor_dn)
            return edge, None

        edge, _ = jax.lax.scan(scan_func, left_edge, (boundary_middle_up, boundary_middle_dn))

        psi = jnp.einsum("mi,mi->", edge, right_edge)
        return psi
