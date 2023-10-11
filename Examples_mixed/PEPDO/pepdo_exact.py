import jax
from jax import numpy as jnp

from netketx.models import AbstractPEPDOOpen


class PEPDOOpenExactL4(AbstractPEPDOOpen):
    def contract_pepdo(self, qn_r, qn_c):
        D = self._D

        left_up_corner_selected = jnp.einsum("ijl,abl->iajb", self.left_up_corner[qn_r[0, 0], ...], jnp.conj(self.left_up_corner[qn_c[0, 0], ...]))
        left_dn_corner_selected = jnp.einsum("ijl,abl->iajb", self.left_dn_corner[qn_r[-1, 0], ...], jnp.conj(self.left_dn_corner[qn_c[-1, 0], ...]))
        right_up_corner_selected = jnp.einsum(
            "ijl,abl->iajb", self.right_up_corner[qn_r[0, -1], ...], jnp.conj(self.right_up_corner[qn_c[0, -1], ...])
        )
        right_dn_corner_selected = jnp.einsum(
            "ijl,abl->iajb", self.right_dn_corner[qn_r[-1, -1], ...], jnp.conj(self.right_dn_corner[qn_c[-1, -1], ...])
        )

        left_up_corner_selected = left_up_corner_selected.reshape((D**2, D**2))
        left_dn_corner_selected = left_dn_corner_selected.reshape((D**2, D**2))
        right_up_corner_selected = right_up_corner_selected.reshape((D**2, D**2))
        right_dn_corner_selected = right_dn_corner_selected.reshape((D**2, D**2))

        left_border_up_selected = jnp.einsum("ijkl,abcl->iajbkc", self.left_border[0, qn_r[1, 0], ...], jnp.conj(self.left_border[0, qn_c[1, 0], ...]))
        left_border_dn_selected = jnp.einsum(
            "ijkl,abcl->iajbkc", self.left_border[-1, qn_r[-2, 0], ...], jnp.conj(self.left_border[-1, qn_c[-2, 0], ...])
        )
        right_border_up_selected = jnp.einsum(
            "ijkl,abcl->iajbkc", self.right_border[0, qn_r[1, -1], ...], jnp.conj(self.right_border[0, qn_c[1, -1], ...])
        )
        right_border_dn_selected = jnp.einsum(
            "ijkl,abcl->iajbkc", self.right_border[-1, qn_r[-2, -1], ...], jnp.conj(self.right_border[-1, qn_c[-2, -1], ...])
        )

        left_border_up_selected = left_border_up_selected.reshape((D**2, D**2, D**2))
        left_border_dn_selected = left_border_dn_selected.reshape((D**2, D**2, D**2))
        right_border_up_selected = right_border_up_selected.reshape((D**2, D**2, D**2))
        right_border_dn_selected = right_border_dn_selected.reshape((D**2, D**2, D**2))

        boundary_left_up = jnp.einsum("ijl,mi->jml", left_border_up_selected, left_up_corner_selected)
        boundary_right_up = jnp.einsum("ijl,ml->mji", right_border_up_selected, right_up_corner_selected)
        boundary_left_dn = jnp.einsum("ijl,mi->jml", left_border_dn_selected, left_dn_corner_selected)
        boundary_right_dn = jnp.einsum("ijl,ml->mji", right_border_dn_selected, right_dn_corner_selected)
        boundary_left_up = boundary_left_up.reshape([D**4, D**2])
        boundary_left_dn = boundary_left_dn.reshape([D**4, D**2])
        boundary_right_up = boundary_right_up.reshape([D**4, D**2])
        boundary_right_dn = boundary_right_dn.reshape([D**4, D**2])

        @jax.checkpoint
        def select_and_contract_border_tensor(tensor, index):
            index_r, index_c = index
            tensor_r = tensor[index_r, ...]
            tensor_c = jnp.conj(tensor[index_c, ...])
            return jnp.einsum("ijkl,abcl->iajbkc", tensor_r, tensor_c)

        up_border_selected = jax.vmap(select_and_contract_border_tensor)(self.up_border, (qn_r[0, 1:-1], qn_c[0, 1:-1]))
        dn_border_selected = jax.vmap(select_and_contract_border_tensor)(self.dn_border, (qn_r[-1, 1:-1], qn_c[-1, 1:-1]))
        up_border_selected = up_border_selected.reshape([-1, D**2, D**2, D**2])
        dn_border_selected = dn_border_selected.reshape([-1, D**2, D**2, D**2])

        @jax.checkpoint
        def select_and_contract_grid_tensor(tensor, index):
            index_r, index_c = index
            return jnp.einsum("ijmnl,abcdl->iajbmcnd", tensor[index_r, ...], jnp.conj(tensor[index_c, ...]))

        grid_middle_up_selected = jax.vmap(select_and_contract_grid_tensor)(self.grid[0, :], (qn_r[1, 1:-1], qn_c[1, 1:-1]))
        grid_middle_dn_selected = jax.vmap(select_and_contract_grid_tensor)(self.grid[-1, :], (qn_r[-2, 1:-1], qn_c[-2, 1:-1]))
        grid_middle_up_selected = grid_middle_up_selected.reshape([-1, D**2, D**2, D**2, D**2])
        grid_middle_dn_selected = grid_middle_dn_selected.reshape([-1, D**2, D**2, D**2, D**2])

        @jax.checkpoint
        def contract_middle_mpo_mps_tensor_up(mpo_tensor, mps_tensor):
            return jnp.einsum("ijkl,mni->jmknl", mpo_tensor, mps_tensor)

        @jax.checkpoint
        def contract_middle_mpo_mps_tensor_dn(mpo_tensor, mps_tensor):
            return jnp.einsum("ijkl,mnl->mjnki", mpo_tensor, mps_tensor)

        boundary_middle_up = jax.vmap(contract_middle_mpo_mps_tensor_up)(grid_middle_up_selected, up_border_selected)
        boundary_middle_dn = jax.vmap(contract_middle_mpo_mps_tensor_dn)(grid_middle_dn_selected, dn_border_selected)
        boundary_middle_up = boundary_middle_up.reshape([self._L - 2, D**4, D**4, D**2])
        boundary_middle_dn = boundary_middle_dn.reshape([self._L - 2, D**4, D**4, D**2])

        left_edge = jnp.einsum("il,jl->ji", boundary_left_up, boundary_left_dn)
        right_edge = jnp.einsum("il,jl->ji", boundary_right_up, boundary_right_dn)

        @jax.checkpoint
        def scan_func(edge, pair):
            tensor_up, tensor_dn = pair
            triangle_tensor = jnp.einsum("ji,ikl->jkl", edge, tensor_up)
            edge = jnp.einsum("jkl,jml->mk", triangle_tensor, tensor_dn)
            return edge, None

        edge, _ = jax.lax.scan(scan_func, left_edge, (boundary_middle_up, boundary_middle_dn))

        rho = jnp.einsum("mi,mi->", edge, right_edge)
        return rho


class PEPDOOpenExact(AbstractPEPDOOpen):
    def contract_pepdo(self, qn_r, qn_c):
        L = self._L
        D = self._D
        Dp0 = D**2

        @jax.checkpoint
        def select_and_contract_corner(tensor, index_r, index_c):
            corner_boundary_tensor = jnp.einsum("ijl,abl->iajb", tensor[index_r, ...], jnp.conj(tensor[index_c, ...]))
            return corner_boundary_tensor.reshape((Dp0, Dp0))

        boundary_left_up = select_and_contract_corner(self.left_up_corner, qn_r[0, 0], qn_c[0, 0])
        boundary_left_dn = select_and_contract_corner(self.left_dn_corner, qn_r[-1, 0], qn_c[-1, 0])
        boundary_right_up = select_and_contract_corner(self.right_up_corner, qn_r[0, -1], qn_c[0, -1])
        boundary_right_dn = select_and_contract_corner(self.right_dn_corner, qn_r[-1, -1], qn_c[-1, -1])
        # print(f"boundary_left_up.shape = {boundary_left_up.shape}")
        # print(f"boundary_right_up.shape = {boundary_right_up.shape}")
        # print(f"boundary_left_dn.shape = {boundary_left_dn.shape}")
        # print(f"boundary_right_dn.shape = {boundary_right_dn.shape}")

        @jax.checkpoint
        def select_and_contract_border_tensor(tensor, index):
            index_r, index_c = index
            boundary_middle = jnp.einsum("ijkl,abcl->iajbkc", tensor[index_r, ...], jnp.conj(tensor[index_c, ...]))
            boundary_middle = boundary_middle.reshape((Dp0, Dp0, Dp0))
            return boundary_middle

        boundary_middle_up = jax.vmap(select_and_contract_border_tensor)(self.up_border, (qn_r[0, 1:-1], qn_c[0, 1:-1]))
        boundary_middle_dn = jax.vmap(select_and_contract_border_tensor)(self.dn_border, (qn_r[-1, 1:-1], qn_c[-1, 1:-1]))
        # print(f"boundary_middle_up.shape = {boundary_middle_up.shape}")
        # print(f"boundary_middle_dn.shape = {boundary_middle_dn.shape}")

        @jax.checkpoint
        def contract_corner_tensors(border_selected, boundary):
            boundary = jnp.einsum("ml,lio->mio", boundary, border_selected)
            boundary = boundary.reshape([-1, Dp0])
            return boundary

        @jax.checkpoint
        def select_and_contract_grid_tensor(tensor, index):
            index_r, index_c = index
            contracted = jnp.einsum("ijmnl,abcdl->iajbmcnd", tensor[index_r, ...], jnp.conj(tensor[index_c, ...]))
            contracted = contracted.reshape((Dp0, Dp0, Dp0, Dp0))
            return contracted

        @jax.checkpoint
        def contract_middle_mpo_mps_tensor(mpo_tensor, mps_tensor):
            # contracted = jnp.einsum("ijkl,mni->jmknl", mpo_tensor, mps_tensor)
            contracted = jnp.einsum("lijk,mnl->minjk", mpo_tensor, mps_tensor)
            contracted_shape = contracted.shape
            Dp0 = contracted_shape[-1]
            contracted = contracted.reshape([contracted_shape[0] * contracted_shape[1], contracted_shape[2] * contracted_shape[3], Dp0])
            return contracted

        for idx in range(L // 2 - 1):
            # print(f"\nidx = {idx}")
            idx_up, idx_dn = idx, -idx - 1

            left_border_up_selected = select_and_contract_border_tensor(self.left_border[idx_up, ...], (qn_r[idx_up + 1, 0], qn_c[idx_up + 1, 0]))
            left_border_dn_selected = select_and_contract_border_tensor(self.left_border[idx_dn, ...], (qn_r[idx_dn - 1, 0], qn_c[idx_dn - 1, 0]))
            right_border_up_selected = select_and_contract_border_tensor(self.right_border[idx_up, ...], (qn_r[idx_up + 1, -1], qn_c[idx_up + 1, -1]))
            right_border_dn_selected = select_and_contract_border_tensor(self.right_border[idx_dn, ...], (qn_r[idx_dn - 1, -1], qn_c[idx_dn - 1, -1]))
            # print(f"right_border_up_selected.shape = {right_border_up_selected.shape}")
            # print(f"right_border_dn_selected.shape = {right_border_dn_selected.shape}")

            boundary_left_up = contract_corner_tensors(left_border_up_selected, boundary_left_up)
            boundary_left_dn = contract_corner_tensors(left_border_dn_selected, boundary_left_dn)
            boundary_right_up = contract_corner_tensors(right_border_up_selected, boundary_right_up)
            boundary_right_dn = contract_corner_tensors(right_border_dn_selected, boundary_right_dn)

            grid_middle_up_selected = jax.vmap(select_and_contract_grid_tensor)(self.grid[idx_up, :], (qn_r[idx_up + 1, 1:-1], qn_c[idx_up + 1, 1:-1]))
            grid_middle_dn_selected = jax.vmap(select_and_contract_grid_tensor)(self.grid[idx_dn, :], (qn_r[idx_dn - 1, 1:-1], qn_c[idx_dn - 1, 1:-1]))
            # print(f"grid_middle_up_selected.shape = {grid_middle_up_selected.shape}")
            # print(f"grid_middle_dn_selected.shape = {grid_middle_dn_selected.shape}")

            boundary_middle_up = jax.vmap(contract_middle_mpo_mps_tensor)(grid_middle_up_selected, boundary_middle_up)
            boundary_middle_dn = jax.vmap(contract_middle_mpo_mps_tensor)(grid_middle_dn_selected, boundary_middle_dn)
            # print(f"boundary_middle_up.shape = {boundary_middle_up.shape}")
            # print(f"boundary_middle_dn.shape = {boundary_middle_dn.shape}")

        # these two are equivalent
        left_edge = jnp.einsum("il,jl->ji", boundary_left_up, boundary_left_dn)
        right_edge = jnp.einsum("il,jl->ji", boundary_right_up, boundary_right_dn)
        # left_edge = jnp.einsum("ml,il->mi", boundary_left_dn, boundary_left_up)
        # right_edge = jnp.einsum("ml,il->mi", boundary_right_dn, boundary_right_up)

        @jax.checkpoint
        def scan_func(edge, pair):
            tensor_up, tensor_dn = pair
            triangle_tensor = jnp.einsum("mi,ijl->mjl", edge, tensor_up)
            edge = jnp.einsum("mjl,mnl->nj", triangle_tensor, tensor_dn)
            return edge, None

        edge, _ = jax.lax.scan(scan_func, left_edge, (boundary_middle_up, boundary_middle_dn))

        rho = jnp.einsum("mi,mi->", edge, right_edge)
        return rho


class PEPDOOpenExactUpDn(AbstractPEPDOOpen):
    def contract_pepdo(self, qn_r, qn_c):
        L = self._L
        D = self._D
        Dp0 = D**2

        @jax.checkpoint
        def select_and_contract_corner(tensor, index_r, index_c):
            corner_boundary_tensor = jnp.einsum("ijl,abl->iajb", tensor[index_r, ...], jnp.conj(tensor[index_c, ...]))
            return corner_boundary_tensor.reshape((Dp0, Dp0))

        boundary_left_up = select_and_contract_corner(self.left_up_corner, qn_r[0, 0], qn_c[0, 0])
        boundary_left_dn = select_and_contract_corner(self.left_dn_corner, qn_r[-1, 0], qn_c[-1, 0])
        boundary_right_up = select_and_contract_corner(self.right_up_corner, qn_r[0, -1], qn_c[0, -1])
        boundary_right_dn = select_and_contract_corner(self.right_dn_corner, qn_r[-1, -1], qn_c[-1, -1])
        # print(f"boundary_left_up.shape = {boundary_left_up.shape}")
        # print(f"boundary_right_up.shape = {boundary_right_up.shape}")
        # print(f"boundary_left_dn.shape = {boundary_left_dn.shape}")
        # print(f"boundary_right_dn.shape = {boundary_right_dn.shape}")

        @jax.checkpoint
        def select_and_contract_border_tensor(tensor, index):
            index_r, index_c = index
            contracted = jnp.einsum("ijkl,abcl->iajbkc", tensor[index_r, ...], jnp.conj(tensor[index_c, ...]))
            contracted = contracted.reshape((Dp0, Dp0, Dp0))
            return contracted

        boundary_middle_up = jax.vmap(select_and_contract_border_tensor)(self.up_border, (qn_r[0, 1:-1], qn_c[0, 1:-1]))
        boundary_middle_dn = jax.vmap(select_and_contract_border_tensor)(self.dn_border, (qn_r[-1, 1:-1], qn_c[-1, 1:-1]))
        # print(f"boundary_middle_up.shape = {boundary_middle_up.shape}")
        # print(f"boundary_middle_dn.shape = {boundary_middle_dn.shape}")

        @jax.checkpoint
        def select_and_contract_grid_tensor(tensor, index):
            index_r, index_c = index
            contracted = jnp.einsum("ijmnl,abcdl->iajbmcnd", tensor[index_r, ...], jnp.conj(tensor[index_c, ...]))
            contracted = contracted.reshape((Dp0, Dp0, Dp0, Dp0))
            return contracted

        @jax.checkpoint
        def contract_middle_mpo_mps_tensor_up(mpo_tensor, mps_tensor):
            contracted = jnp.einsum("ijkl,mni->jmknl", mpo_tensor, mps_tensor)
            contracted_shape = contracted.shape
            Dp0 = contracted_shape[-1]
            contracted = contracted.reshape([contracted_shape[0] * contracted_shape[1], contracted_shape[2] * contracted_shape[3], Dp0])
            return contracted

        @jax.checkpoint
        def contract_middle_mpo_mps_tensor_dn(mpo_tensor, mps_tensor):
            contracted = jnp.einsum("ijkl,mnl->mjnki", mpo_tensor, mps_tensor)
            contracted_shape = contracted.shape
            Dp0 = contracted_shape[-1]
            contracted = contracted.reshape([contracted_shape[0] * contracted_shape[1], contracted_shape[2] * contracted_shape[3], Dp0])
            return contracted

        @jax.checkpoint
        def contract_corner_tensors_up(border_selected, boundary):
            boundary = jnp.einsum("ijl,mi->jml", border_selected, boundary)
            boundary = boundary.reshape([-1, Dp0])
            return boundary

        @jax.checkpoint
        def contract_corner_tensors_dn(border_selected, boundary):
            boundary = jnp.einsum("ijl,ml->mji", border_selected, boundary)
            boundary = boundary.reshape([-1, Dp0])
            return boundary

        for idx in range(L // 2 - 1):
            # print(f"\nidx = {idx}")
            idx_up, idx_dn = idx, -idx - 1

            left_border_up_selected = select_and_contract_border_tensor(self.left_border[idx_up, ...], (qn_r[idx_up + 1, 0], qn_c[idx_up + 1, 0]))
            left_border_dn_selected = select_and_contract_border_tensor(self.left_border[idx_dn, ...], (qn_r[idx_dn - 1, 0], qn_c[idx_dn - 1, 0]))
            right_border_up_selected = select_and_contract_border_tensor(self.right_border[idx_up, ...], (qn_r[idx_up + 1, -1], qn_c[idx_up + 1, -1]))
            right_border_dn_selected = select_and_contract_border_tensor(self.right_border[idx_dn, ...], (qn_r[idx_dn - 1, -1], qn_c[idx_dn - 1, -1]))
            # print(f"left_border_up_selected.shape = {left_border_up_selected.shape}")
            # print(f"left_border_dn_selected.shape = {left_border_dn_selected.shape}")
            # print(f"right_border_up_selected.shape = {right_border_up_selected.shape}")
            # print(f"right_border_dn_selected.shape = {right_border_dn_selected.shape}")

            boundary_left_up = contract_corner_tensors_up(left_border_up_selected, boundary_left_up)
            boundary_left_dn = contract_corner_tensors_dn(left_border_dn_selected, boundary_left_dn)
            boundary_right_up = contract_corner_tensors_up(right_border_up_selected, boundary_right_up)
            boundary_right_dn = contract_corner_tensors_dn(right_border_dn_selected, boundary_right_dn)

            grid_middle_up_selected = jax.vmap(select_and_contract_grid_tensor)(self.grid[idx_up, :], (qn_r[idx_up + 1, 1:-1], qn_c[idx_up + 1, 1:-1]))
            grid_middle_dn_selected = jax.vmap(select_and_contract_grid_tensor)(self.grid[idx_dn, :], (qn_r[idx_dn - 1, 1:-1], qn_c[idx_dn - 1, 1:-1]))
            # print(f"grid_middle_up_selected.shape = {grid_middle_up_selected.shape}")
            # print(f"grid_middle_dn_selected.shape = {grid_middle_dn_selected.shape}")

            boundary_middle_up = jax.vmap(contract_middle_mpo_mps_tensor_up)(grid_middle_up_selected, boundary_middle_up)
            boundary_middle_dn = jax.vmap(contract_middle_mpo_mps_tensor_dn)(grid_middle_dn_selected, boundary_middle_dn)
            # print(f"boundary_middle_up.shape = {boundary_middle_up.shape}")
            # print(f"boundary_middle_dn.shape = {boundary_middle_dn.shape}")

        left_edge = jnp.einsum("il,ml->mi", boundary_left_up, boundary_left_dn)
        right_edge = jnp.einsum("il,ml->mi", boundary_right_up, boundary_right_dn)

        @jax.checkpoint
        def scan_func(edge, pair):
            tensor_up, tensor_dn = pair
            triangle_tensor = jnp.einsum("mi,ijl->mjl", edge, tensor_up)
            edge = jnp.einsum("mjl,mnl->nj", triangle_tensor, tensor_dn)
            return edge, None

        edge, _ = jax.lax.scan(scan_func, left_edge, (boundary_middle_up, boundary_middle_dn))

        rho = jnp.einsum("mi,mi->", edge, right_edge)
        return rho
