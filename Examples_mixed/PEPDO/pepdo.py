import jax
from jax import numpy as jnp
from jax.lax import dynamic_update_slice

from netketx.nn import tensor_svd, tensor_svd_truncated
from netketx.nn import tensor_svd_eigh, tensor_svd_truncated_eigh

from pepdo_abstract import AbstractPEPDOOpen


DEFAULT_EPS = 1e-12


class PEPDOOpenSVD(AbstractPEPDOOpen):
    Dmax: int = 8
    svd_type: str = "eigh"  # default to 'eigh', can also be 'builtin'
    eps: float = DEFAULT_EPS

    def contract_pepdo(self, qn_r, qn_c):
        L = self._L
        D = self._D
        Dmax = self.Dmax
        Dp0 = D**2

        # Choose the appropriate tensor_svd function based on svd_type
        if self.svd_type == "eigh":
            tensor_svd_func = tensor_svd_eigh
            tensor_svd_truncated_func = tensor_svd_truncated_eigh
        elif self.svd_type == "builtin":
            tensor_svd_func = tensor_svd
            tensor_svd_truncated_func = tensor_svd_truncated
        else:
            raise ValueError(f"Invalid svd_type: {self.svd_type}")

        @jax.checkpoint
        def select_and_contract_corner(tensor, index_r, index_c):
            corner_boundary_tensor = jnp.einsum("ijl,abl->iajb", tensor[index_r, ...], jnp.conj(tensor[index_c, ...]))
            return corner_boundary_tensor.reshape((Dp0, Dp0))

        boundary_left_up = select_and_contract_corner(self.left_up_corner, qn_r[0, 0], qn_c[0, 0])
        boundary_left_dn = select_and_contract_corner(self.left_dn_corner, qn_r[-1, 0], qn_c[-1, 0])
        boundary_right_up = select_and_contract_corner(self.right_up_corner, qn_r[0, -1], qn_c[0, -1])
        boundary_right_dn = select_and_contract_corner(self.right_dn_corner, qn_r[-1, -1], qn_c[-1, -1])

        @jax.checkpoint
        def select_and_contract_border_tensor(tensor, index):
            index_r, index_c = index
            boundary_middle = jnp.einsum("ijkl,abcl->iajbkc", tensor[index_r, ...], jnp.conj(tensor[index_c, ...]))
            boundary_middle = boundary_middle.reshape((Dp0, Dp0, Dp0))
            return boundary_middle

        boundary_middle_up = jax.vmap(select_and_contract_border_tensor)(self.up_border, (qn_r[0, 1:-1], qn_c[0, 1:-1]))
        boundary_middle_dn = jax.vmap(select_and_contract_border_tensor)(self.dn_border, (qn_r[-1, 1:-1], qn_c[-1, 1:-1]))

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

        @jax.checkpoint
        def contract_and_pad_left_corner(boundary_tensor1, boundary_tensor2):
            Dp = boundary_tensor2.shape[1]
            boundary_two = jnp.einsum("mo,mnk->onk", boundary_tensor1, boundary_tensor2)
            U, S, Vh = tensor_svd_func(boundary_two, [0], [1, 2])
            boundary1_nopad = jnp.einsum("om,m->mo", U, S)
            boundary1_padded = jnp.zeros((Dmax, Dp0), dtype=self.param_dtype)
            boundary1_padded = dynamic_update_slice(boundary1_padded, boundary1_nopad, (0, 0))
            boundary2_padded = jnp.zeros((Dmax, Dp, Dp0), dtype=self.param_dtype)
            boundary2_padded = dynamic_update_slice(boundary2_padded, Vh, (0, 0, 0))
            return boundary1_padded, boundary2_padded

        @jax.checkpoint
        def contract_and_pad_right_corner(carry_end, boundary):
            boundary_two = jnp.einsum("mo,nmk->onk", boundary, carry_end)
            U, S, Vh = tensor_svd_func(boundary_two, [0], [1, 2])
            boundary_nopad = jnp.einsum("om,m->mo", U, S)
            boundary_padded = jnp.zeros((Dmax, Dp0), dtype=self.param_dtype)
            boundary_padded = dynamic_update_slice(boundary_padded, boundary_nopad, (0, 0))
            boundary2 = jnp.swapaxes(Vh, 0, 1)
            boundary2_padded = jnp.zeros((Dmax, Dmax, Dp0), dtype=self.param_dtype)
            boundary2_padded = dynamic_update_slice(boundary2_padded, boundary2, (0, 0, 0))
            return boundary_padded, boundary2_padded

        @jax.checkpoint
        def scan_fn(carry, inputs):
            carry_next = inputs
            carry_two = jnp.einsum("mio,ijk->mojk", carry, carry_next)
            U_carry, S_carry, carry_next_truncated = tensor_svd_truncated_func(carry_two, [0, 1], [2, 3], Dmax)
            carry_truncated = jnp.einsum("moi,i->mio", U_carry, S_carry)
            return carry_next_truncated, carry_truncated

        for idx in range(L // 2 - 1):
            # print(f"\nidx = {idx}")
            idx_up, idx_dn = idx, -idx - 1

            left_border_up_selected = select_and_contract_border_tensor(self.left_border[idx_up, ...], (qn_r[idx_up + 1, 0], qn_c[idx_up + 1, 0]))
            left_border_dn_selected = select_and_contract_border_tensor(self.left_border[idx_dn, ...], (qn_r[idx_dn - 1, 0], qn_c[idx_dn - 1, 0]))
            right_border_up_selected = select_and_contract_border_tensor(self.right_border[idx_up, ...], (qn_r[idx_up + 1, -1], qn_c[idx_up + 1, -1]))
            right_border_dn_selected = select_and_contract_border_tensor(self.right_border[idx_dn, ...], (qn_r[idx_dn - 1, -1], qn_c[idx_dn - 1, -1]))

            boundary_left_up = contract_corner_tensors(left_border_up_selected, boundary_left_up)
            boundary_left_dn = contract_corner_tensors(left_border_dn_selected, boundary_left_dn)
            boundary_right_up = contract_corner_tensors(right_border_up_selected, boundary_right_up)
            boundary_right_dn = contract_corner_tensors(right_border_dn_selected, boundary_right_dn)

            grid_middle_up_selected = jax.vmap(select_and_contract_grid_tensor)(self.grid[idx_up, :], (qn_r[idx_up + 1, 1:-1], qn_c[idx_up + 1, 1:-1]))
            grid_middle_dn_selected = jax.vmap(select_and_contract_grid_tensor)(self.grid[idx_dn, :], (qn_r[idx_dn - 1, 1:-1], qn_c[idx_dn - 1, 1:-1]))

            boundary_middle_up_tensors = jax.vmap(contract_middle_mpo_mps_tensor)(grid_middle_up_selected, boundary_middle_up)
            boundary_middle_dn_tensors = jax.vmap(contract_middle_mpo_mps_tensor)(grid_middle_dn_selected, boundary_middle_dn)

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

        rho = jnp.einsum("mi,mi->", edge, right_edge)
        return rho
