import jax
from jax import numpy as jnp

from pepdo_abstract import AbstractPEPDOOpen

# comment: missing jnp.conj in the following function


class PEPDOOpenExact(AbstractPEPDOOpen):
    def contract_pepdo(self, qn_r, qn_c):
        D = self._D
        Dp0 = D**2
        L = self._L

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

        def contract_corner_tensors(border_selected, boundary):
            boundary = jnp.einsum("ml,lio->mio", boundary, border_selected)
            boundary = boundary.reshape([-1, Dp0])
            return boundary

        def select_and_contract_border_tensor(tensor, index):
            index_r, index_c = index
            boundary_middle = jnp.einsum("ijkl,abcl->iajbkc", tensor[index_r, ...], jnp.conj(tensor[index_c, ...]))
            boundary_middle = boundary_middle.reshape((Dp0, Dp0, Dp0))
            return boundary_middle

        boundary_middle_up = jax.vmap(select_and_contract_border_tensor)(self.up_border, (qn_r[0, 1:-1], qn_c[0, 1:-1]))
        boundary_middle_dn = jax.vmap(select_and_contract_border_tensor)(self.down_border, (qn_r[-1, 1:-1], qn_c[-1, 1:-1]))
        # print(f"boundary_middle_up.shape = {boundary_middle_up.shape}")
        # print(f"boundary_middle_dn.shape = {boundary_middle_dn.shape}")

        def select_and_contract_border(border, index, index_r, index_c):
            contracted = jnp.einsum("ijkl,abcl->iajbkc", border[index, index_r, ...], jnp.conj(border[index, index_c, ...]))
            contracted = contracted.reshape((Dp0, Dp0, Dp0))
            return contracted

        def select_and_contract_grid_tensor(tensor, index):
            index_r, index_c = index
            contracted = jnp.einsum("ijmnl,abcdl->iajbmcnd", tensor[index_r, ...], jnp.conj(tensor[index_c, ...]))
            contracted = contracted.reshape((Dp0, Dp0, Dp0, Dp0))
            return contracted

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
            # Dp = D ** (2 * (idx + 2))

            left_border_up_selected = select_and_contract_border(self.left_border, idx_up, qn_r[idx_up + 1, 0], qn_c[idx_up + 1, 0])
            left_border_dn_selected = select_and_contract_border(self.left_border, idx_dn, qn_r[idx_dn - 1, 0], qn_c[idx_dn - 1, 0])
            right_border_up_selected = select_and_contract_border(self.right_border, idx_up, qn_r[idx_up + 1, -1], qn_c[idx_up + 1, -1])
            right_border_dn_selected = select_and_contract_border(self.right_border, idx_dn, qn_r[idx_dn - 1, -1], qn_c[idx_dn - 1, -1])
            # print(f"right_border_up_selected.shape = {right_border_up_selected.shape}")
            # print(f"right_border_dn_selected.shape = {right_border_dn_selected.shape}")

            boundary_left_up = contract_corner_tensors(left_border_up_selected, boundary_left_up)
            boundary_left_dn = contract_corner_tensors(left_border_dn_selected, boundary_left_dn)
            boundary_right_up = contract_corner_tensors(right_border_up_selected, boundary_right_up)
            boundary_right_dn = contract_corner_tensors(right_border_dn_selected, boundary_right_dn)

            grid_middle_up_selected = jax.vmap(select_and_contract_grid_tensor)(
                self.grid[idx_up, :], (qn_r[idx_up + 1, 1:-1], qn_c[idx_up + 1, 1:-1])
            )
            grid_middle_dn_selected = jax.vmap(select_and_contract_grid_tensor)(
                self.grid[idx_dn, :], (qn_r[idx_dn - 1, 1:-1], qn_c[idx_dn - 1, 1:-1])
            )
            # print(f"grid_middle_up_selected.shape = {grid_middle_up_selected.shape}")
            # print(f"grid_middle_dn_selected.shape = {grid_middle_dn_selected.shape}")

            boundary_middle_up = jax.vmap(contract_middle_mpo_mps_tensor)(grid_middle_up_selected, boundary_middle_up)
            boundary_middle_dn = jax.vmap(contract_middle_mpo_mps_tensor)(grid_middle_dn_selected, boundary_middle_dn)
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

        rho = jnp.einsum("ij,ij->", edge, right_edge)
        return rho


class PEPDOOpenExactUpDown(AbstractPEPDOOpen):
    def contract_pepdo(self, qn_r, qn_c):
        D = self._D
        Dp0 = D**2
        L = self._L

        def select_and_contract_corner_with_boundary(tensor, index_r, index_c):
            corner_boundary_tensor = jnp.einsum("ijl,abl->iajb", tensor[index_r, ...], jnp.conj(tensor[index_c, ...]))
            return corner_boundary_tensor.reshape((Dp0, Dp0))

        boundary_left_up = select_and_contract_corner_with_boundary(self.left_up_corner, qn_r[0, 0], qn_c[0, 0])
        boundary_left_dn = select_and_contract_corner_with_boundary(self.left_dn_corner, qn_r[-1, 0], qn_c[-1, 0])
        boundary_right_up = select_and_contract_corner_with_boundary(self.right_up_corner, qn_r[0, -1], qn_c[0, -1])
        boundary_right_dn = select_and_contract_corner_with_boundary(self.right_dn_corner, qn_r[-1, -1], qn_c[-1, -1])
        # boundary_left_up = boundary_left_up.reshape((Dp0, Dp0))
        # boundary_right_up = boundary_right_up.reshape((Dp0, Dp0))
        # boundary_left_dn = boundary_left_dn.reshape((Dp0, Dp0))
        # boundary_right_dn = boundary_right_dn.reshape((Dp0, Dp0))
        # print(f"boundary_left_up.shape = {boundary_left_up.shape}")
        # print(f"boundary_right_up.shape = {boundary_right_up.shape}")
        # print(f"boundary_left_dn.shape = {boundary_left_dn.shape}")
        # print(f"boundary_right_dn.shape = {boundary_right_dn.shape}")

        def select_and_contract_border_tensor(tensor, index):
            index_r, index_c = index
            contracted = jnp.einsum("ijkl,abcl->iajbkc", tensor[index_r, ...], jnp.conj(tensor[index_c, ...]))
            contracted = contracted.reshape((Dp0, Dp0, Dp0))
            return contracted

        boundary_middle_up = jax.vmap(select_and_contract_border_tensor)(self.up_border, (qn_r[0, 1:-1], qn_c[0, 1:-1]))
        boundary_middle_dn = jax.vmap(select_and_contract_border_tensor)(self.down_border, (qn_r[-1, 1:-1], qn_c[-1, 1:-1]))
        # print(f"boundary_middle_up.shape = {boundary_middle_up.shape}")
        # print(f"boundary_middle_dn.shape = {boundary_middle_dn.shape}")

        def select_and_contract_border(border, index, index_r, index_c):
            contracted = jnp.einsum("ijkl,abcl->iajbkc", border[index, index_r, ...], jnp.conj(border[index, index_c, ...]))
            contracted = contracted.reshape((Dp0, Dp0, Dp0))
            return contracted

        def select_and_contract_grid_tensor(tensor, index):
            index_r, index_c = index
            contracted = jnp.einsum("ijmnl,abcdl->iajbmcnd", tensor[index_r, ...], jnp.conj(tensor[index_c, ...]))
            contracted = contracted.reshape((Dp0, Dp0, Dp0, Dp0))
            return contracted

        def contract_middle_mpo_mps_tensor_up(mpo_tensor, mps_tensor):
            contracted = jnp.einsum("ijkl,mni->jmknl", mpo_tensor, mps_tensor)
            contracted_shape = contracted.shape
            Dp0 = contracted_shape[-1]
            contracted = contracted.reshape([contracted_shape[0] * contracted_shape[1], contracted_shape[2] * contracted_shape[3], Dp0])
            return contracted

        def contract_middle_mpo_mps_tensor_dn(mpo_tensor, mps_tensor):
            contracted = jnp.einsum("ijkl,mnl->mjnki", mpo_tensor, mps_tensor)
            contracted_shape = contracted.shape
            Dp0 = contracted_shape[-1]
            contracted = contracted.reshape([contracted_shape[0] * contracted_shape[1], contracted_shape[2] * contracted_shape[3], Dp0])
            return contracted

        for idx in range(L // 2 - 1):
            # print(f"\nidx = {idx}")
            idx_up, idx_dn = idx, -idx - 1

            # Dp0 = D ** ((idx + 2))
            Dp = D ** (2 * (idx + 2))

            left_border_up_selected = select_and_contract_border(self.left_border, idx_up, qn_r[idx_up + 1, 0], qn_c[idx_up + 1, 0])
            left_border_dn_selected = select_and_contract_border(self.left_border, idx_dn, qn_r[idx_dn - 1, 0], qn_c[idx_dn - 1, 0])
            right_border_up_selected = select_and_contract_border(self.right_border, idx_up, qn_r[idx_up + 1, -1], qn_c[idx_up + 1, -1])
            right_border_dn_selected = select_and_contract_border(self.right_border, idx_dn, qn_r[idx_dn - 1, -1], qn_c[idx_dn - 1, -1])
            # print(f"right_border_up_selected.shape = {right_border_up_selected.shape}")
            # print(f"right_border_dn_selected.shape = {right_border_dn_selected.shape}")

            boundary_left_up = jnp.einsum("ijl,mi->jml", left_border_up_selected, boundary_left_up)
            boundary_left_dn = jnp.einsum("ijl,ml->mji", left_border_dn_selected, boundary_left_dn)
            boundary_right_up = jnp.einsum("ijl,mi->jml", right_border_up_selected, boundary_right_up)
            boundary_right_dn = jnp.einsum("ijl,ml->mji", right_border_dn_selected, boundary_right_dn)
            boundary_left_up = boundary_left_up.reshape([Dp, Dp0])
            boundary_left_dn = boundary_left_dn.reshape([Dp, Dp0])
            boundary_right_up = boundary_right_up.reshape([Dp, Dp0])
            boundary_right_dn = boundary_right_dn.reshape([Dp, Dp0])
            # print(f"boundary_left_up.shape = {boundary_left_up.shape}")
            # print(f"boundary_left_dn.shape = {boundary_left_dn.shape}")
            # print(f"boundary_right_up.shape = {boundary_right_up.shape}")
            # print(f"boundary_right_dn.shape = {boundary_right_dn.shape}")

            grid_middle_up_selected = jax.vmap(select_and_contract_grid_tensor)(
                self.grid[idx_up, :], (qn_r[idx_up + 1, 1:-1], qn_c[idx_up + 1, 1:-1])
            )
            grid_middle_dn_selected = jax.vmap(select_and_contract_grid_tensor)(
                self.grid[idx_dn, :], (qn_r[idx_dn - 1, 1:-1], qn_c[idx_dn - 1, 1:-1])
            )
            # print(f"grid_middle_up_selected.shape = {grid_middle_up_selected.shape}")
            # print(f"grid_middle_dn_selected.shape = {grid_middle_dn_selected.shape}")

            boundary_middle_up = jax.vmap(contract_middle_mpo_mps_tensor_up)(grid_middle_up_selected, boundary_middle_up)
            boundary_middle_dn = jax.vmap(contract_middle_mpo_mps_tensor_dn)(grid_middle_dn_selected, boundary_middle_dn)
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

        rho = jnp.einsum("ij,ij->", edge, right_edge)
        return rho
