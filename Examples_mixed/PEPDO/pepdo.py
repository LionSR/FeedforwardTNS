import jax
from jax import numpy as jnp

from pepdo_abstract import AbstractPEPDOOpen


class PEPDOOpenExact(AbstractPEPDOOpen):
    def contract_pepdo(self, qn_r, qn_c):
        D = self._D
        L = self._L
        Dp0 = D**2

        def select_and_contract_corner_boundary_bra_ket(bra_tensor, ket_tensor, index):
            corner_boundary_tensor = jnp.einsum("ijl,abl->iajb", bra_tensor[index, ...], ket_tensor[index, ...])
            return corner_boundary_tensor.reshape((Dp0, Dp0))

        boundary_left_up = select_and_contract_corner_boundary_bra_ket(self.left_up_corner, self.left_up_corner, qn_r[0, 0])
        boundary_left_down = select_and_contract_corner_boundary_bra_ket(self.left_down_corner, self.left_down_corner, qn_r[-1, 0])
        boundary_right_up = select_and_contract_corner_boundary_bra_ket(self.right_up_corner, self.right_up_corner, qn_r[0, -1])
        boundary_right_down = select_and_contract_corner_boundary_bra_ket(self.right_down_corner, self.right_down_corner, qn_r[-1, -1])

        # print(f"boundary_left_up.shape = {boundary_left_up.shape}")
        # print(f"boundary_right_up.shape = {boundary_right_up.shape}")
        # print(f"boundary_left_down.shape = {boundary_left_down.shape}")
        # print(f"boundary_right_down.shape = {boundary_right_down.shape}")

        def select_and_contract_border_tensor(tensor, index):
            index_r, index_c = index
            # tensor_r = tensor[index_r, ...]
            # tensor_c = tensor[index_c, ...]
            # print(f"tensor_r.shape = {tensor_r.shape}")
            # print(f"tensor_c.shape = {tensor_c.shape}")
            boundary_middle = jnp.einsum("ijl,abcl->iajb", tensor[index_r, ...], tensor[index_c, ...])
            boundary_middle = boundary_middle.reshape((Dp0, Dp0, Dp0))
            return boundary_middle

        boundary_middle_up = jax.vmap(select_and_contract_border_tensor)(self.up_border, (qn_r[0, 1:-1], qn_c[0, 1:-1]))
        boundary_middle_down = jax.vmap(select_and_contract_border_tensor)(self.down_border, (qn_r[-1, 1:-1], qn_c[-1, 1:-1]))
        # print(f"boundary_middle_up.shape = {boundary_middle_up.shape}")
        # print(f"boundary_middle_down.shape = {boundary_middle_down.shape}")

        # boundary_middle_up = boundary_middle_up.reshape([-1, D**2, D**2, D**2])
        # boundary_middle_down = boundary_middle_down.reshape([-1, D**2, D**2, D**2])
        # print(f"boundary_middle_up.shape = {boundary_middle_up.shape}")
        # print(f"boundary_middle_down.shape = {boundary_middle_down.shape}")

        def select_and_contract_grid_tensor(tensor, index):
            index_r, index_c = index
            # tensor_r = tensor[index_r, ...]
            # tensor_c = tensor[index_c, ...]
            # print(f"tensor_r.shape = {tensor_r.shape}")
            # print(f"tensor_c.shape = {tensor_c.shape}")
            return jnp.einsum("ijmnl,abcdl->iajbmcnd", tensor[index_r, ...], tensor[index_c, ...])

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

            left_border_up_selected = select_border(self.left_border, idx, qn_r[idx + 1, 0], qn_c[idx + 1, 0])
            left_border_down_selected = select_border(self.left_border, -idx - 1, qn_r[-idx - 2, 0], qn_c[-idx - 2, 0])

            right_border_up_selected = select_border(self.right_border, idx, qn_r[idx + 1, -1], qn_c[idx + 1, -1])
            right_border_down_selected = select_border(self.right_border, -idx - 1, qn_r[-idx - 2, -1], qn_c[-idx - 2, -1])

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

            grid_middle_up_selected = jax.vmap(select_and_contract_grid_tensor)(self.grid[idx, :], (qn_r[idx + 1, 1:-1], qn_c[idx + 1, 1:-1]))
            grid_middle_down_selected = jax.vmap(select_and_contract_grid_tensor)(
                self.grid[-idx - 1, :], (qn_r[-idx - 2, 1:-1], qn_c[-idx - 2, 1:-1])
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


class PEPDOOpenExact_updown(AbstractPEPDOOpen):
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
        boundary_middle_down = jax.vmap(select_and_contract_border_tensor)(self.down_border, (qn_r[-1, 1:-1], qn_c[-1, 1:-1]))
        boundary_middle_up = boundary_middle_up.reshape([-1, D**2, D**2, D**2])
        boundary_middle_down = boundary_middle_down.reshape([-1, D**2, D**2, D**2])
        # print(f"boundary_middle_up.shape = {boundary_middle_up.shape}")
        # print(f"boundary_middle_down.shape = {boundary_middle_down.shape}")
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

            left_border_up_selected = select_border(self.left_border, idx, qn_r[idx + 1, 0], qn_c[idx + 1, 0])
            left_border_down_selected = select_border(self.left_border, -idx - 1, qn_r[-idx - 2, 0], qn_c[-idx - 2, 0])

            right_border_up_selected = select_border(self.right_border, idx, qn_r[idx + 1, -1], qn_c[idx + 1, -1])
            right_border_down_selected = select_border(self.right_border, -idx - 1, qn_r[-idx - 2, -1], qn_c[-idx - 2, -1])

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

            grid_middle_up_selected = jax.vmap(select_and_contract_grid_tensor)(self.grid[idx, :], (qn_r[idx + 1, 1:-1], qn_c[idx + 1, 1:-1]))
            grid_middle_down_selected = jax.vmap(select_and_contract_grid_tensor)(
                self.grid[-idx - 1, :], (qn_r[-idx - 2, 1:-1], qn_c[-idx - 2, 1:-1])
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


class PEPDOOpenExactL4(AbstractPEPDOOpen):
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

        grid_middle_up_selected = jax.vmap(select_and_contract_grid_tensor)(self.grid[0, :], (qn_r[1, 1:-1], qn_c[1, 1:-1]))
        grid_middle_down_selected = jax.vmap(select_and_contract_grid_tensor)(self.grid[-1, :], (qn_r[-2, 1:-1], qn_c[-2, 1:-1]))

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
