import jax
from jax import numpy as jnp

from svd_safe import tensor_svd
from svd_safe_eigh import tensor_svd as tensor_svd_eigh

from peps_abstract import AbstractPEPSOpen


def select_tensor(tensor, index):
    return tensor[index, ...]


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

            boundary_left_up = contract_corner_tensors(left_border_up_selected, boundary_left_up)
            boundary_left_down = contract_corner_tensors(left_border_down_selected, boundary_left_down)
            boundary_right_up = contract_corner_tensors(right_border_up_selected, boundary_right_up)
            boundary_right_down = contract_corner_tensors(right_border_down_selected, boundary_right_down)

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

            boundary_middle_up = jax.vmap(contract_middle_mpo_mps_tensor)(grid_middle_up_selected, boundary_middle_up)
            boundary_middle_down = jax.vmap(contract_middle_mpo_mps_tensor)(grid_middle_down_selected, boundary_middle_down)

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


class PEPSOpenExactSVD(AbstractPEPSOpen):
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
            U_left_up, S_left_up, boundary_left_up2 = tensor_svd(boundary_left_up_two, [0], [1, 2])
            boundary_left_up = jnp.einsum("om,m->mo", U_left_up, S_left_up)

            boundary_left_down_two = jnp.einsum("mo,mnk->onk", boundary_left_down, boundary_left_down2)
            U_left_down, S_left_down, boundary_left_down2 = tensor_svd(boundary_left_down_two, [0], [1, 2])
            boundary_left_down = jnp.einsum("om,m->mo", U_left_down, S_left_down)

            boundary_right_up_two = jnp.einsum("mo,nmk->onk", boundary_right_up, boundary_right_up2)
            U_right_up, S_right_up, Vh_right_up = tensor_svd(boundary_right_up_two, [0], [1, 2])
            boundary_right_up = jnp.einsum("om,m->mo", U_right_up, S_right_up)
            boundary_right_up2 = Vh_right_up.transpose([1, 0, 2])

            boundary_right_down_two = jnp.einsum("mo,nmk->onk", boundary_right_down, boundary_right_down2)
            U_right_down, S_right_down, Vh_right_down = tensor_svd(boundary_right_down_two, [0], [1, 2])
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


class PEPSOpenExactTwo(AbstractPEPSOpen):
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


class PEPSOpenExact(AbstractPEPSOpen):
    def contract_peps(self, qn):
        D = self._D

        boundary_left_up = self.left_up_corner[qn[0, 0], ...]
        boundary_left_down = self.left_down_corner[qn[-1, 0], ...]

        boundary_right_up = self.right_up_corner[qn[0, -1], ...]
        boundary_right_down = self.right_down_corner[qn[-1, -1], ...]

        boundary_middle_up = jax.vmap(select_tensor)(self.up_border, qn[0, 1:-1])
        boundary_middle_down = jax.vmap(select_tensor)(self.down_border, qn[-1, 1:-1])

        def contract_corner_tensors(border_selected, boundary):
            # boundary = jnp.einsum("lio,ml->mio", border_selected, boundary)
            boundary = jnp.einsum("ml,lio->mio", boundary, border_selected)
            boundary = boundary.reshape([-1, D])
            return boundary

        def contract_middle_mpo_mps_tensor(mpo_tensor, mps_tensor):
            # contracted = jnp.einsum("ijkl,mni->jmknl", mpo_tensor, mps_tensor)
            contracted = jnp.einsum("lijk,mnl->minjk", mpo_tensor, mps_tensor)
            contracted_shape = contracted.shape
            contracted = contracted.reshape([contracted_shape[0] * contracted_shape[1], contracted_shape[2] * contracted_shape[3], -1])
            return contracted

        for idx in range(self._L // 2 - 1):
            # print(f"\nidx = {idx}")
            idx_up, idx_down = idx, -idx - 1
            left_border_up_selected = self.left_border[idx_up, qn[idx_up + 1, 0], ...]
            left_border_down_selected = self.left_border[idx_down, qn[idx_down - 1, 0], ...]
            # print(f"left_border_up_selected.shape = {left_border_up_selected.shape}")
            # print(f"left_border_down_selected.shape = {left_border_down_selected.shape}")

            right_border_up_selected = self.right_border[idx_up, qn[idx_up + 1, -1], ...]
            right_border_down_selected = self.right_border[idx_down, qn[idx_down - 1, -1], ...]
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

            grid_middle_up_selected = jax.vmap(select_tensor)(self.grid[idx_up, :], qn[idx_up + 1, 1:-1])
            grid_middle_down_selected = jax.vmap(select_tensor)(self.grid[idx_down, :], qn[idx_down - 1, 1:-1])
            # print(f"grid_middle_up_selected.shape = {grid_middle_up_selected.shape}")
            # print(f"grid_middle_down_selected.shape = {grid_middle_down_selected.shape}")

            boundary_middle_up = jax.vmap(contract_middle_mpo_mps_tensor)(grid_middle_up_selected, boundary_middle_up)
            boundary_middle_down = jax.vmap(contract_middle_mpo_mps_tensor)(grid_middle_down_selected, boundary_middle_down)
            # print(f"boundary_middle_up.shape = {boundary_middle_up.shape}")
            # print(f"boundary_middle_down.shape = {boundary_middle_down.shape}")

        left_edge = jnp.einsum("ml,il->mi", boundary_left_down, boundary_left_up)
        right_edge = jnp.einsum("ml,il->mi", boundary_right_down, boundary_right_up)

        @jax.checkpoint
        def scan_func(edge, pair):
            tensor_up, tensor_down = pair
            triangle_tensor = jnp.einsum("mi,ijl->mjl", edge, tensor_up)
            edge = jnp.einsum("mjl,mnl->nj", triangle_tensor, tensor_down)
            return edge, None

        edge, _ = jax.lax.scan(scan_func, left_edge, (boundary_middle_up, boundary_middle_down))

        psi = jnp.einsum("im,im->", edge, right_edge)
        return psi


class PEPSOpenExactUpDown(AbstractPEPSOpen):
    def contract_peps(self, qn):
        D = self._D
        L = self._L

        boundary_left_up = self.left_up_corner[qn[0, 0], ...]
        boundary_left_down = self.left_down_corner[qn[-1, 0], ...]

        boundary_right_up = self.right_up_corner[qn[0, -1], ...]
        boundary_right_down = self.right_down_corner[qn[-1, -1], ...]

        def contract_middle_mpo_mps_tensor_up(mpo_tensor, mps_tensor):
            return jnp.einsum("ijkl,mni->jmknl", mpo_tensor, mps_tensor)

        def contract_middle_mpo_mps_tensor_down(mpo_tensor, mps_tensor):
            return jnp.einsum("ijkl,mnl->mjnki", mpo_tensor, mps_tensor)

        boundary_middle_up = jax.vmap(select_tensor)(self.up_border, qn[0, 1:-1])
        boundary_middle_down = jax.vmap(select_tensor)(self.down_border, qn[-1, 1:-1])

        for idx in range(self._L // 2 - 1):
            # print(f"\nidx = {idx}")
            idx_up, idx_down = idx, -idx - 1
            Dp = D ** (idx + 2)

            left_border_up_selected = self.left_border[idx_up, qn[idx_up + 1, 0], ...]
            left_border_down_selected = self.left_border[idx_down, qn[idx_down - 1, 0], ...]
            # print(f"left_border_up_selected.shape = {left_border_up_selected.shape}")
            # print(f"left_border_down_selected.shape = {left_border_down_selected.shape}")

            right_border_up_selected = self.right_border[idx_up, qn[idx_up + 1, -1], ...]
            right_border_down_selected = self.right_border[idx_down, qn[idx_down - 1, -1], ...]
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

            grid_middle_up_selected = jax.vmap(select_tensor)(self.grid[idx_up, :], qn[idx_up + 1, 1:-1])
            grid_middle_down_selected = jax.vmap(select_tensor)(self.grid[idx_down, :], qn[idx_down - 1, 1:-1])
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


class PEPSOpenExactL4(AbstractPEPSOpen):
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

        up_border_selected = jax.vmap(select_tensor)(self.up_border, qn[0, 1:-1])
        down_border_selected = jax.vmap(select_tensor)(self.down_border, qn[-1, 1:-1])

        grid_middle_up_selected = jax.vmap(select_tensor)(self.grid[0, :], qn[1, 1:-1])
        grid_middle_down_selected = jax.vmap(select_tensor)(self.grid[-1, :], qn[-2, 1:-1])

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
