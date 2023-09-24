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
        boundary_left_dn = self.left_dn_corner[qn[-1, 0], ...]
        boundary_right_up = self.right_up_corner[qn[0, -1], ...]
        boundary_right_dn = self.right_dn_corner[qn[-1, -1], ...]

        boundary_left_up2 = self.up_border[0, qn[0, 1], ...]
        boundary_left_dn2 = self.down_border[0, qn[-1, 1], ...]
        boundary_right_up2 = self.up_border[-1, qn[0, -2], ...]
        boundary_right_dn2 = self.down_border[-1, qn[-1, -2], ...]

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
        boundary_middle_dn = jax.vmap(select_tensor)(self.down_border[1:-1, ...], qn[-1, 2:-2])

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

            # SVD
            boundary_left_up_two = jnp.einsum("mo,mnk->onk", boundary_left_up, boundary_left_up2)
            U_left_up, S_left_up, boundary_left_up2 = tensor_svd_eigh(boundary_left_up_two, [0], [1, 2])
            boundary_left_up = jnp.einsum("om,m->mo", U_left_up, S_left_up)

            boundary_left_dn_two = jnp.einsum("mo,mnk->onk", boundary_left_dn, boundary_left_dn2)
            U_left_dn, S_left_dn, boundary_left_dn2 = tensor_svd_eigh(boundary_left_dn_two, [0], [1, 2])
            boundary_left_dn = jnp.einsum("om,m->mo", U_left_dn, S_left_dn)

            boundary_right_up_two = jnp.einsum("mo,nmk->onk", boundary_right_up, boundary_right_up2)
            U_right_up, S_right_up, Vh_right_up = tensor_svd_eigh(boundary_right_up_two, [0], [1, 2])
            boundary_right_up = jnp.einsum("om,m->mo", U_right_up, S_right_up)
            boundary_right_up2 = Vh_right_up.transpose([1, 0, 2])

            boundary_right_dn_two = jnp.einsum("mo,nmk->onk", boundary_right_dn, boundary_right_dn2)
            U_right_dn, S_right_dn, Vh_right_dn = tensor_svd_eigh(boundary_right_dn_two, [0], [1, 2])
            boundary_right_dn = jnp.einsum("om,m->mo", U_right_dn, S_right_dn)
            boundary_right_dn2 = Vh_right_dn.transpose([1, 0, 2])

            # Grid
            grid_middle_up_selected = jax.vmap(select_tensor)(self.grid[idx_up, 1:-1], qn[idx_up + 1, 2:-2])
            grid_middle_dn_selected = jax.vmap(select_tensor)(self.grid[idx_dn, 1:-1], qn[idx_dn - 1, 2:-2])

            boundary_middle_up = jax.vmap(contract_middle_mpo_mps_tensor)(grid_middle_up_selected, boundary_middle_up)
            boundary_middle_dn = jax.vmap(contract_middle_mpo_mps_tensor)(grid_middle_dn_selected, boundary_middle_dn)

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


class PEPSOpenExactSVD(AbstractPEPSOpen):
    def contract_peps(self, qn):
        D = self._D

        boundary_left_up = self.left_up_corner[qn[0, 0], ...]
        boundary_left_dn = self.left_dn_corner[qn[-1, 0], ...]
        boundary_right_up = self.right_up_corner[qn[0, -1], ...]
        boundary_right_dn = self.right_dn_corner[qn[-1, -1], ...]

        boundary_left_up2 = self.up_border[0, qn[0, 1], ...]
        boundary_left_dn2 = self.down_border[0, qn[-1, 1], ...]
        boundary_right_up2 = self.up_border[-1, qn[0, -2], ...]
        boundary_right_dn2 = self.down_border[-1, qn[-1, -2], ...]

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
        boundary_middle_dn = jax.vmap(select_tensor)(self.down_border[1:-1, ...], qn[-1, 2:-2])

        for idx in range(self._L // 2 - 1):
            # print(f"\nidx = {idx}")
            idx_up, idx_dn = idx, -idx - 1
            left_border_up_selected = self.left_border[idx_up, qn[idx_up + 1, 0], ...]
            left_border_dn_selected = self.left_border[idx_dn, qn[idx_dn - 1, 0], ...]
            right_border_up_selected = self.right_border[idx_up, qn[idx_up + 1, -1], ...]
            right_border_dn_selected = self.right_border[idx_dn, qn[idx_dn - 1, -1], ...]
            # print(f"left_border_up_selected.shape = {left_border_up_selected.shape}")
            # print(f"left_border_dn_selected.shape = {left_border_dn_selected.shape}")
            # print(f"right_border_up_selected.shape = {right_border_up_selected.shape}")
            # print(f"right_border_dn_selected.shape = {right_border_dn_selected.shape}")

            boundary_left_up = contract_corner_tensors(left_border_up_selected, boundary_left_up)
            boundary_left_dn = contract_corner_tensors(left_border_dn_selected, boundary_left_dn)
            boundary_right_up = contract_corner_tensors(right_border_up_selected, boundary_right_up)
            boundary_right_dn = contract_corner_tensors(right_border_dn_selected, boundary_right_dn)
            # print(f"boundary_left_up.shape = {boundary_left_up.shape}")
            # print(f"boundary_left_dn.shape = {boundary_left_dn.shape}")
            # print(f"boundary_right_up.shape = {boundary_right_up.shape}")
            # print(f"boundary_right_dn.shape = {boundary_right_dn.shape}")

            left_border_up2_selected = select_tensor(self.grid[idx_up, 0, ...], qn[idx_up + 1, 1])
            left_border_dn2_selected = select_tensor(self.grid[idx_dn, 0, ...], qn[idx_dn - 1, 1])
            right_border_up2_selected = select_tensor(self.grid[idx_up, -1, ...], qn[idx_up + 1, -2])
            right_border_dn2_selected = select_tensor(self.grid[idx_dn, -1, ...], qn[idx_dn - 1, -2])

            boundary_left_up2 = contract_middle_mpo_mps_tensor(left_border_up2_selected, boundary_left_up2)
            boundary_left_dn2 = contract_middle_mpo_mps_tensor(left_border_dn2_selected, boundary_left_dn2)
            boundary_right_up2 = contract_middle_mpo_mps_tensor(right_border_up2_selected, boundary_right_up2)
            boundary_right_dn2 = contract_middle_mpo_mps_tensor(right_border_dn2_selected, boundary_right_dn2)

            # SVD
            boundary_left_up_two = jnp.einsum("mo,mnk->onk", boundary_left_up, boundary_left_up2)
            U_left_up, S_left_up, boundary_left_up2 = tensor_svd(boundary_left_up_two, [0], [1, 2])
            boundary_left_up = jnp.einsum("om,m->mo", U_left_up, S_left_up)

            boundary_left_dn_two = jnp.einsum("mo,mnk->onk", boundary_left_dn, boundary_left_dn2)
            U_left_dn, S_left_dn, boundary_left_dn2 = tensor_svd(boundary_left_dn_two, [0], [1, 2])
            boundary_left_dn = jnp.einsum("om,m->mo", U_left_dn, S_left_dn)

            boundary_right_up_two = jnp.einsum("mo,nmk->onk", boundary_right_up, boundary_right_up2)
            U_right_up, S_right_up, Vh_right_up = tensor_svd(boundary_right_up_two, [0], [1, 2])
            boundary_right_up = jnp.einsum("om,m->mo", U_right_up, S_right_up)
            boundary_right_up2 = Vh_right_up.transpose([1, 0, 2])

            boundary_right_dn_two = jnp.einsum("mo,nmk->onk", boundary_right_dn, boundary_right_dn2)
            U_right_dn, S_right_dn, Vh_right_dn = tensor_svd(boundary_right_dn_two, [0], [1, 2])
            boundary_right_dn = jnp.einsum("om,m->mo", U_right_dn, S_right_dn)
            boundary_right_dn2 = Vh_right_dn.transpose([1, 0, 2])

            # Grid
            grid_middle_up_selected = jax.vmap(select_tensor)(self.grid[idx_up, 1:-1], qn[idx_up + 1, 2:-2])
            grid_middle_dn_selected = jax.vmap(select_tensor)(self.grid[idx_dn, 1:-1], qn[idx_dn - 1, 2:-2])
            # print(f"grid_middle_up_selected.shape = {grid_middle_up_selected.shape}")
            # print(f"grid_middle_dn_selected.shape = {grid_middle_dn_selected.shape}")

            boundary_middle_up = jax.vmap(contract_middle_mpo_mps_tensor)(grid_middle_up_selected, boundary_middle_up)
            boundary_middle_dn = jax.vmap(contract_middle_mpo_mps_tensor)(grid_middle_dn_selected, boundary_middle_dn)
            # print(f"boundary_middle_up.shape = {boundary_middle_up.shape}")
            # print(f"boundary_middle_dn.shape = {boundary_middle_dn.shape}")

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


class PEPSOpenExactTwo(AbstractPEPSOpen):
    def contract_peps(self, qn):
        D = self._D

        boundary_left_up = self.left_up_corner[qn[0, 0], ...]
        boundary_left_dn = self.left_dn_corner[qn[-1, 0], ...]
        boundary_right_up = self.right_up_corner[qn[0, -1], ...]
        boundary_right_dn = self.right_dn_corner[qn[-1, -1], ...]

        boundary_left_up2 = self.up_border[0, qn[0, 1], ...]
        boundary_left_dn2 = self.down_border[0, qn[-1, 1], ...]
        boundary_right_up2 = self.up_border[-1, qn[0, -2], ...]
        boundary_right_dn2 = self.down_border[-1, qn[-1, -2], ...]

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
        boundary_middle_dn = jax.vmap(select_tensor)(self.down_border[1:-1, ...], qn[-1, 2:-2])

        for idx in range(self._L // 2 - 1):
            # print(f"\nidx = {idx}")
            idx_up, idx_dn = idx, -idx - 1
            left_border_up_selected = self.left_border[idx_up, qn[idx_up + 1, 0], ...]
            left_border_dn_selected = self.left_border[idx_dn, qn[idx_dn - 1, 0], ...]
            right_border_up_selected = self.right_border[idx_up, qn[idx_up + 1, -1], ...]
            right_border_dn_selected = self.right_border[idx_dn, qn[idx_dn - 1, -1], ...]
            # print(f"left_border_up_selected.shape = {left_border_up_selected.shape}")
            # print(f"left_border_dn_selected.shape = {left_border_dn_selected.shape}")
            # print(f"right_border_up_selected.shape = {right_border_up_selected.shape}")
            # print(f"right_border_dn_selected.shape = {right_border_dn_selected.shape}")

            boundary_left_up = contract_corner_tensors(left_border_up_selected, boundary_left_up)
            boundary_left_dn = contract_corner_tensors(left_border_dn_selected, boundary_left_dn)
            boundary_right_up = contract_corner_tensors(right_border_up_selected, boundary_right_up)
            boundary_right_dn = contract_corner_tensors(right_border_dn_selected, boundary_right_dn)
            # print(f"boundary_left_up.shape = {boundary_left_up.shape}")
            # print(f"boundary_left_dn.shape = {boundary_left_dn.shape}")
            # print(f"boundary_right_up.shape = {boundary_right_up.shape}")
            # print(f"boundary_right_dn.shape = {boundary_right_dn.shape}")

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
            # print(f"grid_middle_up_selected.shape = {grid_middle_up_selected.shape}")
            # print(f"grid_middle_dn_selected.shape = {grid_middle_dn_selected.shape}")

            boundary_middle_up = jax.vmap(contract_middle_mpo_mps_tensor)(grid_middle_up_selected, boundary_middle_up)
            boundary_middle_dn = jax.vmap(contract_middle_mpo_mps_tensor)(grid_middle_dn_selected, boundary_middle_dn)
            # print(f"boundary_middle_up.shape = {boundary_middle_up.shape}")
            # print(f"boundary_middle_dn.shape = {boundary_middle_dn.shape}")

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


class PEPSOpenExact(AbstractPEPSOpen):
    def contract_peps(self, qn):
        D = self._D

        boundary_left_up = self.left_up_corner[qn[0, 0], ...]
        boundary_left_dn = self.left_dn_corner[qn[-1, 0], ...]

        boundary_right_up = self.right_up_corner[qn[0, -1], ...]
        boundary_right_dn = self.right_dn_corner[qn[-1, -1], ...]

        boundary_middle_up = jax.vmap(select_tensor)(self.up_border, qn[0, 1:-1])
        boundary_middle_dn = jax.vmap(select_tensor)(self.down_border, qn[-1, 1:-1])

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
            idx_up, idx_dn = idx, -idx - 1
            left_border_up_selected = self.left_border[idx_up, qn[idx_up + 1, 0], ...]
            left_border_dn_selected = self.left_border[idx_dn, qn[idx_dn - 1, 0], ...]
            # print(f"left_border_up_selected.shape = {left_border_up_selected.shape}")
            # print(f"left_border_dn_selected.shape = {left_border_dn_selected.shape}")

            right_border_up_selected = self.right_border[idx_up, qn[idx_up + 1, -1], ...]
            right_border_dn_selected = self.right_border[idx_dn, qn[idx_dn - 1, -1], ...]
            # print(f"right_border_up_selected.shape = {right_border_up_selected.shape}")
            # print(f"right_border_dn_selected.shape = {right_border_dn_selected.shape}")

            boundary_left_up = contract_corner_tensors(left_border_up_selected, boundary_left_up)
            boundary_left_dn = contract_corner_tensors(left_border_dn_selected, boundary_left_dn)
            boundary_right_up = contract_corner_tensors(right_border_up_selected, boundary_right_up)
            boundary_right_dn = contract_corner_tensors(right_border_dn_selected, boundary_right_dn)
            # print(f"boundary_left_up.shape = {boundary_left_up.shape}")
            # print(f"boundary_left_dn.shape = {boundary_left_dn.shape}")
            # print(f"boundary_right_up.shape = {boundary_right_up.shape}")
            # print(f"boundary_right_dn.shape = {boundary_right_dn.shape}")

            grid_middle_up_selected = jax.vmap(select_tensor)(self.grid[idx_up, :], qn[idx_up + 1, 1:-1])
            grid_middle_dn_selected = jax.vmap(select_tensor)(self.grid[idx_dn, :], qn[idx_dn - 1, 1:-1])
            # print(f"grid_middle_up_selected.shape = {grid_middle_up_selected.shape}")
            # print(f"grid_middle_dn_selected.shape = {grid_middle_dn_selected.shape}")

            boundary_middle_up = jax.vmap(contract_middle_mpo_mps_tensor)(grid_middle_up_selected, boundary_middle_up)
            boundary_middle_dn = jax.vmap(contract_middle_mpo_mps_tensor)(grid_middle_dn_selected, boundary_middle_dn)
            # print(f"boundary_middle_up.shape = {boundary_middle_up.shape}")
            # print(f"boundary_middle_dn.shape = {boundary_middle_dn.shape}")

        left_edge = jnp.einsum("ml,il->mi", boundary_left_dn, boundary_left_up)
        right_edge = jnp.einsum("ml,il->mi", boundary_right_dn, boundary_right_up)

        @jax.checkpoint
        def scan_func(edge, pair):
            tensor_up, tensor_dn = pair
            triangle_tensor = jnp.einsum("mi,ijl->mjl", edge, tensor_up)
            edge = jnp.einsum("mjl,mnl->nj", triangle_tensor, tensor_dn)
            return edge, None

        edge, _ = jax.lax.scan(scan_func, left_edge, (boundary_middle_up, boundary_middle_dn))

        psi = jnp.einsum("im,im->", edge, right_edge)
        return psi


class PEPSOpenExactUpDown(AbstractPEPSOpen):
    def contract_peps(self, qn):
        D = self._D
        L = self._L

        boundary_left_up = self.left_up_corner[qn[0, 0], ...]
        boundary_left_dn = self.left_dn_corner[qn[-1, 0], ...]

        boundary_right_up = self.right_up_corner[qn[0, -1], ...]
        boundary_right_dn = self.right_dn_corner[qn[-1, -1], ...]

        def contract_middle_mpo_mps_tensor_up(mpo_tensor, mps_tensor):
            return jnp.einsum("ijkl,mni->jmknl", mpo_tensor, mps_tensor)

        def contract_middle_mpo_mps_tensor_dn(mpo_tensor, mps_tensor):
            return jnp.einsum("ijkl,mnl->mjnki", mpo_tensor, mps_tensor)

        boundary_middle_up = jax.vmap(select_tensor)(self.up_border, qn[0, 1:-1])
        boundary_middle_dn = jax.vmap(select_tensor)(self.down_border, qn[-1, 1:-1])

        for idx in range(self._L // 2 - 1):
            # print(f"\nidx = {idx}")
            idx_up, idx_dn = idx, -idx - 1
            Dp = D ** (idx + 2)

            left_border_up_selected = self.left_border[idx_up, qn[idx_up + 1, 0], ...]
            left_border_dn_selected = self.left_border[idx_dn, qn[idx_dn - 1, 0], ...]
            # print(f"left_border_up_selected.shape = {left_border_up_selected.shape}")
            # print(f"left_border_dn_selected.shape = {left_border_dn_selected.shape}")

            right_border_up_selected = self.right_border[idx_up, qn[idx_up + 1, -1], ...]
            right_border_dn_selected = self.right_border[idx_dn, qn[idx_dn - 1, -1], ...]
            # print(f"right_border_up_selected.shape = {right_border_up_selected.shape}")
            # print(f"right_border_dn_selected.shape = {right_border_dn_selected.shape}")

            boundary_left_up = jnp.einsum("ijl,mi->jml", left_border_up_selected, boundary_left_up)
            boundary_left_dn = jnp.einsum("ijl,ml->mji", left_border_dn_selected, boundary_left_dn)
            # print(f"boundary_left_up.shape = {boundary_left_up.shape}")
            # print(f"boundary_left_dn.shape = {boundary_left_dn.shape}")

            boundary_right_up = jnp.einsum("ijl,mi->jml", right_border_up_selected, boundary_right_up)
            boundary_right_dn = jnp.einsum("ijl,ml->mji", right_border_dn_selected, boundary_right_dn)
            # print(f"boundary_right_up.shape = {boundary_right_up.shape}")
            # print(f"boundary_right_dn.shape = {boundary_right_dn.shape}")

            boundary_left_up = boundary_left_up.reshape([Dp, D])
            boundary_left_dn = boundary_left_dn.reshape([Dp, D])
            boundary_right_up = boundary_right_up.reshape([Dp, D])
            boundary_right_dn = boundary_right_dn.reshape([Dp, D])
            # print(f"boundary_left_up.shape = {boundary_left_up.shape}")
            # print(f"boundary_left_dn.shape = {boundary_left_dn.shape}")
            # print(f"boundary_right_up.shape = {boundary_right_up.shape}")
            # print(f"boundary_right_dn.shape = {boundary_right_dn.shape}")

            grid_middle_up_selected = jax.vmap(select_tensor)(self.grid[idx_up, :], qn[idx_up + 1, 1:-1])
            grid_middle_dn_selected = jax.vmap(select_tensor)(self.grid[idx_dn, :], qn[idx_dn - 1, 1:-1])
            # print(f"grid_middle_up_selected.shape = {grid_middle_up_selected.shape}")
            # print(f"grid_middle_dn_selected.shape = {grid_middle_dn_selected.shape}")

            boundary_middle_up = jax.vmap(contract_middle_mpo_mps_tensor_up)(grid_middle_up_selected, boundary_middle_up)
            boundary_middle_dn = jax.vmap(contract_middle_mpo_mps_tensor_dn)(grid_middle_dn_selected, boundary_middle_dn)
            # print(f"boundary_middle_up.shape = {boundary_middle_up.shape}")
            # print(f"boundary_middle_dn.shape = {boundary_middle_dn.shape}")

            boundary_middle_up = boundary_middle_up.reshape([L - 2, Dp, Dp, D])
            boundary_middle_dn = boundary_middle_dn.reshape([L - 2, Dp, Dp, D])
            # print(f"boundary_middle_up.shape = {boundary_middle_up.shape}")
            # print(f"boundary_middle_dn.shape = {boundary_middle_dn.shape}")

        left_edge = jnp.einsum("il,jl->ji", boundary_left_up, boundary_left_dn)
        right_edge = jnp.einsum("il,jl->ji", boundary_right_up, boundary_right_dn)

        @jax.checkpoint
        def scan_func(edge, pair):
            tensor_up, tensor_dn = pair
            triangle_tensor = jnp.einsum("ji,ikl->jkl", edge, tensor_up)
            edge = jnp.einsum("jkl,jml->mk", triangle_tensor, tensor_dn)
            return edge, None

        edge, _ = jax.lax.scan(scan_func, left_edge, (boundary_middle_up, boundary_middle_dn))

        psi = jnp.einsum("ij,ij->", edge, right_edge)
        return psi


class PEPSOpenExactL4(AbstractPEPSOpen):
    def contract_peps(self, qn):
        left_up_corner_selected = self.left_up_corner[qn[0, 0], ...]
        left_dn_corner_selected = self.left_dn_corner[qn[-1, 0], ...]

        right_up_corner_selected = self.right_up_corner[qn[0, -1], ...]
        right_dn_corner_selected = self.right_dn_corner[qn[-1, -1], ...]

        left_border_up_selected = self.left_border[0, qn[1, 0], ...]
        left_border_dn_selected = self.left_border[-1, qn[-2, 0], ...]

        right_border_up_selected = self.right_border[0, qn[1, -1], ...]
        right_border_dn_selected = self.right_border[-1, qn[-2, -1], ...]

        boundary_left_up = jnp.einsum("ijl,mi->jml", left_border_up_selected, left_up_corner_selected)
        boundary_left_dn = jnp.einsum("ijl,ml->mji", left_border_dn_selected, left_dn_corner_selected)

        boundary_right_up = jnp.einsum("ijl,mi->jml", right_border_up_selected, right_up_corner_selected)
        boundary_right_dn = jnp.einsum("ijl,ml->mji", right_border_dn_selected, right_dn_corner_selected)

        boundary_left_up = boundary_left_up.reshape([self._D**2, self._D])
        boundary_left_dn = boundary_left_dn.reshape([self._D**2, self._D])

        boundary_right_up = boundary_right_up.reshape([self._D**2, self._D])
        boundary_right_dn = boundary_right_dn.reshape([self._D**2, self._D])

        up_border_selected = jax.vmap(select_tensor)(self.up_border, qn[0, 1:-1])
        down_border_selected = jax.vmap(select_tensor)(self.down_border, qn[-1, 1:-1])

        grid_middle_up_selected = jax.vmap(select_tensor)(self.grid[0, :], qn[1, 1:-1])
        grid_middle_dn_selected = jax.vmap(select_tensor)(self.grid[-1, :], qn[-2, 1:-1])

        def contract_middle_mpo_mps_tensor_up(mpo_tensor, mps_tensor):
            return jnp.einsum("ijkl,mni->jmknl", mpo_tensor, mps_tensor)

        def contract_middle_mpo_mps_tensor_dn(mpo_tensor, mps_tensor):
            return jnp.einsum("ijkl,mnl->mjnki", mpo_tensor, mps_tensor)

        boundary_middle_up = jax.vmap(contract_middle_mpo_mps_tensor_up)(grid_middle_up_selected, up_border_selected)
        boundary_middle_dn = jax.vmap(contract_middle_mpo_mps_tensor_dn)(grid_middle_dn_selected, down_border_selected)

        boundary_middle_up = boundary_middle_up.reshape([self._L - 2, self._D**2, self._D**2, self._D])
        boundary_middle_dn = boundary_middle_dn.reshape([self._L - 2, self._D**2, self._D**2, self._D])

        left_edge = jnp.einsum("il,jl->ji", boundary_left_up, boundary_left_dn)
        right_edge = jnp.einsum("il,jl->ji", boundary_right_up, boundary_right_dn)

        @jax.checkpoint
        def scan_func(edge, pair):
            tensor_up, tensor_dn = pair
            triangle_tensor = jnp.einsum("ji,ikl->jkl", edge, tensor_up)
            edge = jnp.einsum("jkl,jml->mk", triangle_tensor, tensor_dn)
            return edge, None

        edge, _ = jax.lax.scan(scan_func, left_edge, (boundary_middle_up, boundary_middle_dn))

        psi = jnp.einsum("ij,ij->", edge, right_edge)
        return psi
