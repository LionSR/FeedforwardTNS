import jax
from jax import numpy as jnp

from svd_safe import tensor_svd, tensor_svd_truncated_static

from svd_safe_eigh import tensor_svd as tensor_svd_eigh, tensor_svd_truncated_static as tensor_svd_truncated_static_eigh

# from svd_eigh_safe import tensor_svd as tensor_svd_eigh, tensor_svd_truncated_static as tensor_svd_truncated_static_eigh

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
        boundary_left_down = self.left_down_corner[qn[-1, 0], ...]
        boundary_right_up = self.right_up_corner[qn[0, -1], ...]
        boundary_right_down = self.right_down_corner[qn[-1, -1], ...]

        boundary_left_up2 = self.up_border[0, qn[0, 1], ...]
        boundary_left_down2 = self.down_border[0, qn[-1, 1], ...]
        boundary_right_up2 = self.up_border[-1, qn[0, -2], ...]
        boundary_right_down2 = self.down_border[-1, qn[-1, -2], ...]

        boundary_middle_up = jax.vmap(select_tensor)(self.up_border[1:-1, ...], qn[0, 2:-2])
        boundary_middle_down = jax.vmap(select_tensor)(self.down_border[1:-1, ...], qn[-1, 2:-2])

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
            U, S, Vh = tensor_svd_eigh(boundary_two, [0], [1, 2])
            # U, S, Vh = tensor_svd(boundary_two, [0], [1, 2])
            boundary1 = jnp.einsum("om,m->mo", U, S)
            return boundary1, Vh

        def contract_right_corner(boundary_tensor1, boundary_tensor2):
            boundary_two = jnp.einsum("mo,nmk->onk", boundary_tensor1, boundary_tensor2)
            U, S, boundary2 = tensor_svd_eigh(boundary_two, [0], [1, 2])
            # U, S, boundary2 = tensor_svd(boundary_two, [0], [1, 2])
            boundary1 = jnp.einsum("om,m->mo", U, S)
            boundary2 = jnp.swapaxes(boundary2, 0, 1)
            return boundary1, boundary2

        def contract_and_truncate_left_corner_two(boundary_tensor1, boundary_tensor2):
            boundary_two = jnp.einsum("mio,ijk->mojk", boundary_tensor1, boundary_tensor2)
            # U, S, Vh = tensor_svd_truncated_static_eigh(boundary_two, [0, 1], [2, 3], Dmax)
            U, S, Vh = tensor_svd_truncated_static(boundary_two, [0, 1], [2, 3], Dmax)
            boundary1_truncated = jnp.einsum("moi,i->mio", U, S)
            return boundary1_truncated, Vh

        for idx in range(self._L // 2 - 1):
            # print(f"\nidx = {idx}")
            idx_up, idx_down = idx, -idx - 1

            left_border_up_selected = self.left_border[idx_up, qn[idx_up + 1, 0], ...]
            left_border_down_selected = self.left_border[idx_down, qn[idx_down - 1, 0], ...]
            right_border_up_selected = self.right_border[idx_up, qn[idx_up + 1, -1], ...]
            right_border_down_selected = self.right_border[idx_down, qn[idx_down - 1, -1], ...]

            boundary_left_up = contract_corner_tensors(left_border_up_selected, boundary_left_up)
            boundary_left_down = contract_corner_tensors(left_border_down_selected, boundary_left_down)
            boundary_right_up = contract_corner_tensors(right_border_up_selected, boundary_right_up)
            boundary_right_down = contract_corner_tensors(right_border_down_selected, boundary_right_down)
            # print(f"\nboundary_left_up.shape = {boundary_left_up.shape}")
            # print(f"boundary_left_down.shape = {boundary_left_down.shape}")
            # print(f"boundary_right_up.shape = {boundary_right_up.shape}")
            # print(f"boundary_right_down.shape = {boundary_right_down.shape}")

            left_border_up2_selected = select_tensor(self.grid[idx_up, 0, ...], qn[idx_up + 1, 1])
            left_border_down2_selected = select_tensor(self.grid[idx_down, 0, ...], qn[idx_down - 1, 1])
            right_border_up2_selected = select_tensor(self.grid[idx_up, -1, ...], qn[idx_up + 1, -2])
            right_border_down2_selected = select_tensor(self.grid[idx_down, -1, ...], qn[idx_down - 1, -2])

            boundary_left_up2 = contract_middle_mpo_mps_tensor(left_border_up2_selected, boundary_left_up2)
            boundary_left_down2 = contract_middle_mpo_mps_tensor(left_border_down2_selected, boundary_left_down2)
            boundary_right_up2 = contract_middle_mpo_mps_tensor(right_border_up2_selected, boundary_right_up2)
            boundary_right_down2 = contract_middle_mpo_mps_tensor(right_border_down2_selected, boundary_right_down2)
            # print(f"\nboundary_left_up2.shape = {boundary_left_up2.shape}")
            # print(f"boundary_left_down2.shape = {boundary_left_down2.shape}")
            # print(f"boundary_right_up2.shape = {boundary_right_up2.shape}")
            # print(f"boundary_right_down2.shape = {boundary_right_down2.shape}")

            grid_middle_up_selected = jax.vmap(select_tensor)(self.grid[idx_up, 1:-1], qn[idx_up + 1, 2:-2])
            grid_middle_down_selected = jax.vmap(select_tensor)(self.grid[idx_down, 1:-1], qn[idx_down - 1, 2:-2])

            boundary_middle_up_tensors = contract_middle_mpo_mps(grid_middle_up_selected, boundary_middle_up)
            boundary_middle_down_tensors = contract_middle_mpo_mps(grid_middle_down_selected, boundary_middle_down)
            # print(f"\ngrid_middle_up_selected.shape = {grid_middle_up_selected.shape}")
            # print(f"grid_middle_down_selected.shape = {grid_middle_down_selected.shape}")
            # print(f"\nboundary_middle_up_tensors.shape = {boundary_middle_up_tensors.shape}")
            # print(f"boundary_middle_down_tensors.shape = {boundary_middle_down_tensors.shape}")

            boundary_left_up3 = boundary_middle_up_tensors[0, ...]
            boundary_left_down3 = boundary_middle_down_tensors[0, ...]

            # print(f"\nboundary_left_up.shape = {boundary_left_up.shape}")
            # print(f"boundary_left_up2.shape = {boundary_left_up2.shape}")
            # print(f"boundary_left_up3.shape = {boundary_left_up3.shape}")
            # print(f"boundary_left_down.shape = {boundary_left_down.shape}")
            # print(f"boundary_left_down2.shape = {boundary_left_down2.shape}")
            # print(f"boundary_left_down3.shape = {boundary_left_down3.shape}")

            boundary_left_up, boundary_left_up2 = contract_left_corner(boundary_left_up, boundary_left_up2)
            boundary_left_down, boundary_left_down2 = contract_left_corner(boundary_left_down, boundary_left_down2)
            boundary_left_up2, boundary_left_up3 = contract_and_truncate_left_corner_two(boundary_left_up2, boundary_left_up3)
            boundary_left_down2, boundary_left_down3 = contract_and_truncate_left_corner_two(boundary_left_down2, boundary_left_down3)

            # print(f"\nboundary_left_up.shape = {boundary_left_up.shape}")
            # print(f"boundary_left_up2.shape = {boundary_left_up2.shape}")
            # print(f"boundary_left_up3.shape = {boundary_left_up3.shape}")
            # print(f"boundary_left_down.shape = {boundary_left_down.shape}")
            # print(f"boundary_left_down2.shape = {boundary_left_down2.shape}")
            # print(f"boundary_left_down3.shape = {boundary_left_down3.shape}")

            def scan_fn(carry, inputs):
                carry_two = jnp.einsum("mio,ijk->mojk", carry, inputs)
                # U_carry, S_carry, carry_next_truncated = tensor_svd_truncated_static(carry_two, [0, 1], [2, 3], Dmax)
                U_carry, S_carry, carry_next_truncated = tensor_svd_truncated_static_eigh(carry_two, [0, 1], [2, 3], Dmax)
                # jax.debug.print("S_carry={x}", x=S_carry)
                # jax.debug.print("U_carry={x}", x=U_carry)
                # jax.debug.print("Vh_carry={x}", x=carry_next_truncated)

                carry_truncated = jnp.einsum("moi,i->mio", U_carry, S_carry)
                # print(f"carry_truncated.shape = {carry_truncated.shape}")
                return carry_next_truncated, carry_truncated

            carry_end_up, boundary_middle_up_shifted = jax.lax.scan(scan_fn, boundary_left_up3, boundary_middle_up_tensors[1:, ...])
            carry_end_down, boundary_middle_down_shifted = jax.lax.scan(scan_fn, boundary_left_down3, boundary_middle_down_tensors[1:, ...])

            # print(f"carry_end_up.shape = {carry_end_up.shape}")
            # print(f"boundary_middle_up_shifted.shape = {boundary_middle_up_shifted.shape}")

            def contract_and_truncate_right_corner_two(boundary_tensor1, boundary_tensor2):
                boundary_two = jnp.einsum("ijk,mio->jkmo", boundary_tensor1, boundary_tensor2)
                U, S, boundary2_truncated = tensor_svd_truncated_static(boundary_two, [0, 1], [2, 3], Dmax)
                # U, S, boundary2_truncated = tensor_svd_truncated_static_eigh(boundary_two, [0, 1], [2, 3], Dmax)

                boundary1_truncated = jnp.einsum("jki->ijk", U)
                boundary2_truncated = jnp.einsum("imo,i->mio", boundary2_truncated, S)
                # U, S, boundary2_truncated = tensor_svd_truncated_static(boundary_two, [2, 3], [0, 1], Dmax)
                # boundary1_truncated = jnp.einsum("jki,i->ijk", U, S)
                # boundary1_truncated = jnp.einsum("jki,i->ijk", U, S)
                # boundary2_truncated = jnp.swapaxes(boundary2_truncated, 0, 1)
                return boundary1_truncated, boundary2_truncated

            boundary_right_up2, boundary_right_up3 = contract_and_truncate_right_corner_two(boundary_right_up2, carry_end_up)
            boundary_right_down2, boundary_right_down3 = contract_and_truncate_right_corner_two(boundary_right_down2, carry_end_down)

            boundary_right_up, boundary_right_up2 = contract_right_corner(boundary_right_up, boundary_right_up2)
            boundary_right_down, boundary_right_down2 = contract_right_corner(boundary_right_down, boundary_right_down2)

            # print(f"\nboundary_right_up.shape = {boundary_right_up.shape}")
            # print(f"boundary_right_up2.shape = {boundary_right_up2.shape}")
            # print(f"boundary_right_down.shape = {boundary_right_down.shape}")
            # print(f"boundary_right_down2.shape = {boundary_right_down2.shape}")

            # print(f"\nboundary_right_up2.shape = {boundary_right_up2.shape}")
            # print(f"boundary_right_up3.shape = {boundary_right_up3.shape}")
            # print(f"boundary_right_down2.shape = {boundary_right_down2.shape}")
            # print(f"boundary_right_down3.shape = {boundary_right_down3.shape}")

            boundary_right_up3 = jnp.expand_dims(boundary_right_up3, axis=0)
            boundary_right_down3 = jnp.expand_dims(boundary_right_down3, axis=0)
            boundary_middle_up = jnp.concatenate([boundary_middle_up_shifted, boundary_right_up3], axis=0)
            boundary_middle_down = jnp.concatenate([boundary_middle_down_shifted, boundary_right_down3], axis=0)
            # print(f"\nboundary_middle_up.shape = {boundary_middle_up.shape}")
            # print(f"boundary_middle_down.shape = {boundary_middle_down.shape}")

        left_edge = jnp.einsum("ml,il->mi", boundary_left_down, boundary_left_up)
        right_edge = jnp.einsum("ml,il->mi", boundary_right_down, boundary_right_up)

        triangle_tensor_left = jnp.einsum("mi,ijl->mjl", left_edge, boundary_left_up2)
        left_edge = jnp.einsum("mjl,mnl->nj", triangle_tensor_left, boundary_left_down2)
        triangle_tensor_right = jnp.einsum("mi,jil->mjl", right_edge, boundary_right_up2)
        right_edge = jnp.einsum("mjl,nml->nj", triangle_tensor_right, boundary_right_down2)

        @jax.checkpoint
        def scan_func(edge, pair):
            tensor_up, tensor_down = pair
            triangle_tensor = jnp.einsum("mi,ijl->mjl", edge, tensor_up)
            edge = jnp.einsum("mjl,mnl->nj", triangle_tensor, tensor_down)
            return edge, None

        edge, _ = jax.lax.scan(scan_func, left_edge, (boundary_middle_up, boundary_middle_down))

        psi = jnp.einsum("mi,mi->", edge, right_edge)
        return psi


class PEPSOpenSVDEigh(AbstractPEPSOpen):
    Dmax: int = 4

    def contract_peps(self, qn):
        D = self._D
        Dmax = self.Dmax

        boundary_left_up = self.left_up_corner[qn[0, 0], ...]
        boundary_left_down = self.left_down_corner[qn[-1, 0], ...]
        boundary_right_up = self.right_up_corner[qn[0, -1], ...]
        boundary_right_down = self.right_down_corner[qn[-1, -1], ...]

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
        boundary_middle_down = jax.vmap(select_tensor)(self.down_border, qn[-1, 1:-1])

        def scan_fn(carry, inputs):
            carry_next = inputs
            carry_two = jnp.einsum("mio,ijk->mojk", carry, carry_next)
            U_carry, S_carry, carry_next_truncated = tensor_svd_truncated_static_eigh(carry_two, [0, 1], [2, 3], Dmax)
            # U_carry, S_carry, carry_next_truncated = tensor_svd_truncated_static(carry_two, [0, 1], [2, 3], Dmax)
            carry_truncated = jnp.einsum("moi,i->mio", U_carry, S_carry)
            # print(f"carry_truncated.shape = {carry_truncated.shape}")
            return carry_next_truncated, carry_truncated

        def contract_and_pad_left_corner(boundary_tensor1, boundary_tensor2):
            Dp = boundary_tensor2.shape[1]
            boundary_two = jnp.einsum("mo,mnk->onk", boundary_tensor1, boundary_tensor2)
            U, S, Vh = tensor_svd_eigh(boundary_two, [0], [1, 2])
            boundary1_nopad = jnp.einsum("om,m->mo", U, S)
            boundary1_padded = jnp.zeros((Dmax, D), dtype=self.param_dtype)
            # boundary1_padded = DEFAULT_EPS * jnp.ones((Dmax, D), dtype=self.param_dtype)
            boundary1_padded = jax.lax.dynamic_update_slice(boundary1_padded, boundary1_nopad, (0, 0))
            boundary2_padded = jnp.zeros((Dmax, Dp, D), dtype=self.param_dtype)
            # boundary2_padded = DEFAULT_EPS * jnp.ones((Dmax, Dp, D), dtype=self.param_dtype)
            boundary2_padded = jax.lax.dynamic_update_slice(boundary2_padded, Vh, (0, 0, 0))
            return boundary1_padded, boundary2_padded

        for idx in range(self._L // 2 - 1):
            # print(f"\nidx = {idx}")
            idx_up, idx_down = idx, -idx - 1
            left_border_up_selected = self.left_border[idx_up, qn[idx_up + 1, 0], ...]
            left_border_down_selected = self.left_border[idx_down, qn[idx_down - 1, 0], ...]
            right_border_up_selected = self.right_border[idx_up, qn[idx_up + 1, -1], ...]
            right_border_down_selected = self.right_border[idx_down, qn[idx_down - 1, -1], ...]

            boundary_left_up = contract_corner_tensors(left_border_up_selected, boundary_left_up)
            boundary_left_down = contract_corner_tensors(left_border_down_selected, boundary_left_down)
            boundary_right_up = contract_corner_tensors(right_border_up_selected, boundary_right_up)
            boundary_right_down = contract_corner_tensors(right_border_down_selected, boundary_right_down)

            grid_middle_up_selected = jax.vmap(select_tensor)(self.grid[idx_up, ...], qn[idx_up + 1, 1:-1])
            grid_middle_down_selected = jax.vmap(select_tensor)(self.grid[idx_down, ...], qn[idx_down - 1, 1:-1])

            boundary_middle_up_tensors = contract_middle_mpo_mps(grid_middle_up_selected, boundary_middle_up)
            boundary_middle_down_tensors = contract_middle_mpo_mps(grid_middle_down_selected, boundary_middle_down)

            boundary_left_up2 = boundary_middle_up_tensors[0, ...]
            boundary_left_down2 = boundary_middle_down_tensors[0, ...]

            boundary_left_up, boundary_left_up2_padded = contract_and_pad_left_corner(boundary_left_up, boundary_left_up2)
            boundary_left_down, boundary_left_down2_padded = contract_and_pad_left_corner(boundary_left_down, boundary_left_down2)

            carry_end_up, boundary_middle_up_shifted = jax.lax.scan(scan_fn, boundary_left_up2_padded, boundary_middle_up_tensors[1:, ...])
            carry_end_down, boundary_middle_down_shifted = jax.lax.scan(scan_fn, boundary_left_down2_padded, boundary_middle_down_tensors[1:, ...])

            # print(f"boundary_right_up.shape = {boundary_right_up.shape}")
            # print(f"carry_end_up.shape = {carry_end_up.shape}")

            # def contract_and_pad_right_corner(carry_end, boundary):
            #     boundary_two = jnp.einsum("mo,mnk->onk", boundary, carry_end)
            #     U, S, Vh = tensor_svd_eigh(boundary_two, [0], [1, 2])
            #     boundary_nopad = jnp.einsum("om,m->mo", U, S)
            #     boundary_padded = jnp.zeros((Dmax, D), dtype=self.param_dtype)
            #     boundary_padded = jax.lax.dynamic_update_slice(boundary_padded, boundary_nopad, (0, 0))
            #     boundary2 = Vh.transpose([1, 0, 2])
            #     boundary2_padded = jnp.zeros((Dmax, Dmax, D), dtype=self.param_dtype)
            #     boundary2_padded = jax.lax.dynamic_update_slice(boundary2_padded, boundary2, (0, 0, 0))
            #     return boundary_padded, boundary2_padded

            # boundary_right_up, boundary_right_up2_padded = contract_and_pad_right_corner(carry_end_up, boundary_right_up)
            # boundary_right_down, boundary_right_down2_padded = contract_and_pad_right_corner(carry_end_down, boundary_right_down)

            # actually S should be merged with boundary_right_up2_padded/boundary_right_down2_padded
            boundary_right_up_two = jnp.einsum("mo,nmk->onk", boundary_right_up, carry_end_up)
            U_right_up, S_right_up, Vh_right_up = tensor_svd_eigh(boundary_right_up_two, [0], [1, 2])
            boundary_right_up_nopad = jnp.einsum("om,m->mo", U_right_up, S_right_up)
            boundary_right_up = jnp.zeros((Dmax, D), dtype=self.param_dtype)
            # boundary_right_up = DEFAULT_EPS * jnp.ones((Dmax, D), dtype=self.param_dtype)
            boundary_right_up = jax.lax.dynamic_update_slice(boundary_right_up, boundary_right_up_nopad, (0, 0))
            # boundary_right_up2 = Vh_right_up.transpose([1, 0, 2])
            boundary_right_up2 = jnp.swapaxes(Vh_right_up, 0, 1)
            boundary_right_up2_padded = jnp.zeros((Dmax, Dmax, D), dtype=self.param_dtype)
            # boundary_right_up2_padded = DEFAULT_EPS * jnp.ones((Dmax, Dmax, D), dtype=self.param_dtype)
            boundary_right_up2_padded = jax.lax.dynamic_update_slice(boundary_right_up2_padded, boundary_right_up2, (0, 0, 0))

            boundary_right_down_two = jnp.einsum("mo,nmk->onk", boundary_right_down, carry_end_down)
            U_right_down, S_right_down, Vh_right_down = tensor_svd_eigh(boundary_right_down_two, [0], [1, 2])
            boundary_right_down_nopad = jnp.einsum("om,m->mo", U_right_down, S_right_down)
            boundary_right_down = jnp.zeros((Dmax, D), dtype=self.param_dtype)
            # boundary_right_down = DEFAULT_EPS * jnp.ones((Dmax, D), dtype=self.param_dtype)
            boundary_right_down = jax.lax.dynamic_update_slice(boundary_right_down, boundary_right_down_nopad, (0, 0))
            # boundary_right_down2 = Vh_right_down.transpose([1, 0, 2])
            boundary_right_down2 = jnp.swapaxes(Vh_right_down, 0, 1)
            boundary_right_down2_padded = jnp.zeros((Dmax, Dmax, D), dtype=self.param_dtype)
            # boundary_right_down2_padded = DEFAULT_EPS * jnp.ones((Dmax, Dmax, D), dtype=self.param_dtype)
            boundary_right_down2_padded = jax.lax.dynamic_update_slice(boundary_right_down2_padded, boundary_right_down2, (0, 0, 0))

            boundary_right_up2_padded = jnp.expand_dims(boundary_right_up2_padded, axis=0)
            boundary_right_down2_padded = jnp.expand_dims(boundary_right_down2_padded, axis=0)
            boundary_middle_up = jnp.concatenate([boundary_middle_up_shifted, boundary_right_up2_padded], axis=0)
            boundary_middle_down = jnp.concatenate([boundary_middle_down_shifted, boundary_right_down2_padded], axis=0)

        left_edge = jnp.einsum("ml,il->mi", boundary_left_down, boundary_left_up)
        right_edge = jnp.einsum("ml,il->mi", boundary_right_down, boundary_right_up)

        @jax.checkpoint
        def scan_func(edge, pair):
            tensor_up, tensor_down = pair
            triangle_tensor = jnp.einsum("mi,ijl->mjl", edge, tensor_up)
            edge = jnp.einsum("mjl,mnl->nj", triangle_tensor, tensor_down)
            return edge, None

        edge, _ = jax.lax.scan(scan_func, left_edge, (boundary_middle_up, boundary_middle_down))

        psi = jnp.einsum("mi,mi->", edge, right_edge)
        return psi


class PEPSOpenSVD(AbstractPEPSOpen):
    Dmax: int = 4

    def contract_peps(self, qn):
        D = self._D
        Dmax = self.Dmax

        boundary_left_up = self.left_up_corner[qn[0, 0], ...]
        boundary_left_down = self.left_down_corner[qn[-1, 0], ...]
        boundary_right_up = self.right_up_corner[qn[0, -1], ...]
        boundary_right_down = self.right_down_corner[qn[-1, -1], ...]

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
        boundary_middle_down = jax.vmap(select_tensor)(self.down_border, qn[-1, 1:-1])

        def scan_fn(carry, inputs):
            carry_next = inputs
            carry_two = jnp.einsum("mio,ijk->mojk", carry, carry_next)
            U_carry, S_carry, carry_next_truncated = tensor_svd_truncated_static(carry_two, [0, 1], [2, 3], Dmax)
            carry_truncated = jnp.einsum("moi,i->mio", U_carry, S_carry)
            # print(f"carry_truncated.shape = {carry_truncated.shape}")
            return carry_next_truncated, carry_truncated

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

        for idx in range(self._L // 2 - 1):
            # print(f"\nidx = {idx}")
            idx_up, idx_down = idx, -idx - 1
            left_border_up_selected = self.left_border[idx_up, qn[idx_up + 1, 0], ...]
            left_border_down_selected = self.left_border[idx_down, qn[idx_down - 1, 0], ...]
            right_border_up_selected = self.right_border[idx_up, qn[idx_up + 1, -1], ...]
            right_border_down_selected = self.right_border[idx_down, qn[idx_down - 1, -1], ...]

            boundary_left_up = contract_corner_tensors(left_border_up_selected, boundary_left_up)
            boundary_left_down = contract_corner_tensors(left_border_down_selected, boundary_left_down)
            boundary_right_up = contract_corner_tensors(right_border_up_selected, boundary_right_up)
            boundary_right_down = contract_corner_tensors(right_border_down_selected, boundary_right_down)

            grid_middle_up_selected = jax.vmap(select_tensor)(self.grid[idx_up, ...], qn[idx_up + 1, 1:-1])
            grid_middle_down_selected = jax.vmap(select_tensor)(self.grid[idx_down, ...], qn[idx_down - 1, 1:-1])

            boundary_middle_up_tensors = contract_middle_mpo_mps(grid_middle_up_selected, boundary_middle_up)
            boundary_middle_down_tensors = contract_middle_mpo_mps(grid_middle_down_selected, boundary_middle_down)

            boundary_left_up2 = boundary_middle_up_tensors[0, ...]
            boundary_left_down2 = boundary_middle_down_tensors[0, ...]

            boundary_left_up, boundary_left_up2_padded = contract_and_pad_left_corner(boundary_left_up, boundary_left_up2)
            boundary_left_down, boundary_left_down2_padded = contract_and_pad_left_corner(boundary_left_down, boundary_left_down2)

            carry_end_up, boundary_middle_up_shifted = jax.lax.scan(scan_fn, boundary_left_up2_padded, boundary_middle_up_tensors[1:, ...])
            carry_end_down, boundary_middle_down_shifted = jax.lax.scan(scan_fn, boundary_left_down2_padded, boundary_middle_down_tensors[1:, ...])

            # print(f"boundary_right_up.shape = {boundary_right_up.shape}")
            # print(f"carry_end_up.shape = {carry_end_up.shape}")

            # def contract_and_pad_right_corner(carry_end, boundary):
            #     boundary_two = jnp.einsum("mo,mnk->onk", boundary, carry_end)
            #     U, S, Vh = tensor_svd(boundary_two, [0], [1, 2])
            #     boundary_nopad = jnp.einsum("om,m->mo", U, S)
            #     boundary_padded = jnp.zeros((Dmax, D), dtype=self.param_dtype)
            #     boundary_padded = jax.lax.dynamic_update_slice(boundary_padded, boundary_nopad, (0, 0))
            #     boundary2 = Vh.transpose([1, 0, 2])
            #     boundary2_padded = jnp.zeros((Dmax, Dmax, D), dtype=self.param_dtype)
            #     boundary2_padded = jax.lax.dynamic_update_slice(boundary2_padded, boundary2, (0, 0, 0))
            #     return boundary_padded, boundary2_padded

            # boundary_right_up, boundary_right_up2_padded = contract_and_pad_right_corner(carry_end_up, boundary_right_up)
            # boundary_right_down, boundary_right_down2_padded = contract_and_pad_right_corner(carry_end_down, boundary_right_down)

            # actually S should be merged with boundary_right_up2_padded/boundary_right_down2_padded
            boundary_right_up_two = jnp.einsum("mo,nmk->onk", boundary_right_up, carry_end_up)
            U_right_up, S_right_up, Vh_right_up = tensor_svd(boundary_right_up_two, [0], [1, 2])
            boundary_right_up_nopad = jnp.einsum("om,m->mo", U_right_up, S_right_up)
            boundary_right_up = jnp.zeros((Dmax, D), dtype=self.param_dtype)
            boundary_right_up = jax.lax.dynamic_update_slice(boundary_right_up, boundary_right_up_nopad, (0, 0))
            # boundary_right_up2 = Vh_right_up.transpose([1, 0, 2])
            boundary_right_up2 = jnp.swapaxes(Vh_right_up, 0, 1)
            boundary_right_up2_padded = jnp.zeros((Dmax, Dmax, D), dtype=self.param_dtype)
            boundary_right_up2_padded = jax.lax.dynamic_update_slice(boundary_right_up2_padded, boundary_right_up2, (0, 0, 0))

            boundary_right_down_two = jnp.einsum("mo,nmk->onk", boundary_right_down, carry_end_down)
            U_right_down, S_right_down, Vh_right_down = tensor_svd(boundary_right_down_two, [0], [1, 2])
            boundary_right_down_nopad = jnp.einsum("om,m->mo", U_right_down, S_right_down)
            boundary_right_down = jnp.zeros((Dmax, D), dtype=self.param_dtype)
            boundary_right_down = jax.lax.dynamic_update_slice(boundary_right_down, boundary_right_down_nopad, (0, 0))
            # boundary_right_down2 = Vh_right_down.transpose([1, 0, 2])
            boundary_right_down2 = jnp.swapaxes(Vh_right_down, 0, 1)

            boundary_right_down2_padded = jnp.zeros((Dmax, Dmax, D), dtype=self.param_dtype)
            boundary_right_down2_padded = jax.lax.dynamic_update_slice(boundary_right_down2_padded, boundary_right_down2, (0, 0, 0))

            boundary_right_up2_padded = jnp.expand_dims(boundary_right_up2_padded, axis=0)
            boundary_right_down2_padded = jnp.expand_dims(boundary_right_down2_padded, axis=0)
            boundary_middle_up = jnp.concatenate([boundary_middle_up_shifted, boundary_right_up2_padded], axis=0)
            boundary_middle_down = jnp.concatenate([boundary_middle_down_shifted, boundary_right_down2_padded], axis=0)

        left_edge = jnp.einsum("ml,il->mi", boundary_left_down, boundary_left_up)
        right_edge = jnp.einsum("ml,il->mi", boundary_right_down, boundary_right_up)

        @jax.checkpoint
        def scan_func(edge, pair):
            tensor_up, tensor_down = pair
            triangle_tensor = jnp.einsum("mi,ijl->mjl", edge, tensor_up)
            edge = jnp.einsum("mjl,mnl->nj", triangle_tensor, tensor_down)
            return edge, None

        edge, _ = jax.lax.scan(scan_func, left_edge, (boundary_middle_up, boundary_middle_down))

        psi = jnp.einsum("mi,mi->", edge, right_edge)
        return psi


class PEPSOpenExactSVDEigh(AbstractPEPSOpen):
    def contract_peps(self, qn):
        D = self._D

        boundary_left_up = self.left_up_corner[qn[0, 0], ...]
        boundary_left_down = self.left_down_corner[qn[-1, 0], ...]
        boundary_right_up = self.right_up_corner[qn[0, -1], ...]
        boundary_right_down = self.right_down_corner[qn[-1, -1], ...]

        boundary_left_up2 = self.up_border[0, qn[0, 1], ...]
        boundary_left_down2 = self.down_border[0, qn[-1, 1], ...]
        boundary_right_up2 = self.up_border[-1, qn[0, -2], ...]
        boundary_right_down2 = self.down_border[-1, qn[-1, -2], ...]

        def contract_corner_tensors(border_selected, boundary):
            # boundary = jnp.einsum("lio,ml->mio", border_selected, boundary)
            boundary = jnp.einsum("ml,lio->mio", boundary, border_selected)
            boundary = boundary.reshape([-1, D])
            return boundary

        def contract_middle_mpo_mps_tensor(mpo_tensor, mps_tensor):
            contracted = jnp.einsum("lijk,mnl->minjk", mpo_tensor, mps_tensor)
            contracted_shape = contracted.shape
            contracted = contracted.reshape([contracted_shape[0] * contracted_shape[1], contracted_shape[2] * contracted_shape[3], -1])
            return contracted

        boundary_middle_up = jax.vmap(select_tensor)(self.up_border[1:-1, ...], qn[0, 2:-2])
        boundary_middle_down = jax.vmap(select_tensor)(self.down_border[1:-1, ...], qn[-1, 2:-2])

        for idx in range(self._L // 2 - 1):
            # print(f"\nidx = {idx}")
            idx_up, idx_down = idx, -idx - 1
            left_border_up_selected = self.left_border[idx_up, qn[idx_up + 1, 0], ...]
            left_border_down_selected = self.left_border[idx_down, qn[idx_down - 1, 0], ...]
            right_border_up_selected = self.right_border[idx_up, qn[idx_up + 1, -1], ...]
            right_border_down_selected = self.right_border[idx_down, qn[idx_down - 1, -1], ...]
            # print(f"left_border_up_selected.shape = {left_border_up_selected.shape}")
            # print(f"left_border_down_selected.shape = {left_border_down_selected.shape}")
            # print(f"right_border_up_selected.shape = {right_border_up_selected.shape}")
            # print(f"right_border_down_selected.shape = {right_border_down_selected.shape}")

            boundary_left_up = contract_corner_tensors(left_border_up_selected, boundary_left_up)
            boundary_left_down = contract_corner_tensors(left_border_down_selected, boundary_left_down)
            boundary_right_up = contract_corner_tensors(right_border_up_selected, boundary_right_up)
            boundary_right_down = contract_corner_tensors(right_border_down_selected, boundary_right_down)
            # print(f"boundary_left_up.shape = {boundary_left_up.shape}")
            # print(f"boundary_left_down.shape = {boundary_left_down.shape}")
            # print(f"boundary_right_up.shape = {boundary_right_up.shape}")
            # print(f"boundary_right_down.shape = {boundary_right_down.shape}")

            left_border_up2_selected = select_tensor(self.grid[idx_up, 0, ...], qn[idx_up + 1, 1])
            left_border_down2_selected = select_tensor(self.grid[idx_down, 0, ...], qn[idx_down - 1, 1])
            right_border_up2_selected = select_tensor(self.grid[idx_up, -1, ...], qn[idx_up + 1, -2])
            right_border_down2_selected = select_tensor(self.grid[idx_down, -1, ...], qn[idx_down - 1, -2])

            boundary_left_up2 = contract_middle_mpo_mps_tensor(left_border_up2_selected, boundary_left_up2)
            boundary_left_down2 = contract_middle_mpo_mps_tensor(left_border_down2_selected, boundary_left_down2)
            boundary_right_up2 = contract_middle_mpo_mps_tensor(right_border_up2_selected, boundary_right_up2)
            boundary_right_down2 = contract_middle_mpo_mps_tensor(right_border_down2_selected, boundary_right_down2)

            # SVD
            boundary_left_up_two = jnp.einsum("mo,mnk->onk", boundary_left_up, boundary_left_up2)
            U_left_up, S_left_up, boundary_left_up2 = tensor_svd_eigh(boundary_left_up_two, [0], [1, 2])
            boundary_left_up = jnp.einsum("om,m->mo", U_left_up, S_left_up)

            boundary_left_down_two = jnp.einsum("mo,mnk->onk", boundary_left_down, boundary_left_down2)
            U_left_down, S_left_down, boundary_left_down2 = tensor_svd_eigh(boundary_left_down_two, [0], [1, 2])
            boundary_left_down = jnp.einsum("om,m->mo", U_left_down, S_left_down)

            boundary_right_up_two = jnp.einsum("mo,nmk->onk", boundary_right_up, boundary_right_up2)
            U_right_up, S_right_up, Vh_right_up = tensor_svd_eigh(boundary_right_up_two, [0], [1, 2])
            boundary_right_up = jnp.einsum("om,m->mo", U_right_up, S_right_up)
            boundary_right_up2 = Vh_right_up.transpose([1, 0, 2])

            boundary_right_down_two = jnp.einsum("mo,nmk->onk", boundary_right_down, boundary_right_down2)
            U_right_down, S_right_down, Vh_right_down = tensor_svd_eigh(boundary_right_down_two, [0], [1, 2])
            boundary_right_down = jnp.einsum("om,m->mo", U_right_down, S_right_down)
            boundary_right_down2 = Vh_right_down.transpose([1, 0, 2])

            # Grid
            grid_middle_up_selected = jax.vmap(select_tensor)(self.grid[idx_up, 1:-1], qn[idx_up + 1, 2:-2])
            grid_middle_down_selected = jax.vmap(select_tensor)(self.grid[idx_down, 1:-1], qn[idx_down - 1, 2:-2])
            # print(f"grid_middle_up_selected.shape = {grid_middle_up_selected.shape}")
            # print(f"grid_middle_down_selected.shape = {grid_middle_down_selected.shape}")

            boundary_middle_up = jax.vmap(contract_middle_mpo_mps_tensor)(grid_middle_up_selected, boundary_middle_up)
            boundary_middle_down = jax.vmap(contract_middle_mpo_mps_tensor)(grid_middle_down_selected, boundary_middle_down)
            # print(f"boundary_middle_up.shape = {boundary_middle_up.shape}")
            # print(f"boundary_middle_down.shape = {boundary_middle_down.shape}")

        left_edge = jnp.einsum("ml,il->mi", boundary_left_down, boundary_left_up)
        right_edge = jnp.einsum("ml,il->mi", boundary_right_down, boundary_right_up)

        triangle_tensor_left = jnp.einsum("mi,ijl->mjl", left_edge, boundary_left_up2)
        left_edge = jnp.einsum("mjl,mnl->nj", triangle_tensor_left, boundary_left_down2)
        triangle_tensor_right = jnp.einsum("mi,jil->mjl", right_edge, boundary_right_up2)
        right_edge = jnp.einsum("mjl,nml->nj", triangle_tensor_right, boundary_right_down2)

        @jax.checkpoint
        def scan_func(edge, pair):
            tensor_up, tensor_down = pair
            triangle_tensor = jnp.einsum("mi,ijl->mjl", edge, tensor_up)
            edge = jnp.einsum("mjl,mnl->nj", triangle_tensor, tensor_down)
            return edge, None

        edge, _ = jax.lax.scan(scan_func, left_edge, (boundary_middle_up, boundary_middle_down))

        psi = jnp.einsum("mi,mi->", edge, right_edge)
        return psi
