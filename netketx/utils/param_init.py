import flax
import jax.numpy as jnp
import numpy as np
import math


def identity_initializer(args, vs_parameters):
    params = flax.core.unfreeze(vs_parameters)

    if args.model == "NDM":
        N = args.N
        params["Mixed"]["Symm"]["kernel"] = params["Mixed"]["Symm"]["kernel"].at[0:N, 0:N].set(jnp.pi * jnp.eye(N) / 2)
        params["Mixed"]["ASymm"]["kernel"] = params["Mixed"]["ASymm"]["kernel"].at[0:N, 0:N].set(jnp.pi * jnp.eye(N) / 2)
    elif args.model == "MPDO":
        d = 2
        D = args.bond_dim_mpdo
        N = args.N
        Χ = args.kraus_dim
        bell_pair = jnp.diag(jnp.ones(2)) / jnp.sqrt(2)
        if args.pbc:
            # we do not want to set the variational density matrix to be exactly the identity
            # because that will leads to exploding/vanishing gradients
            # params["tensors"] = jnp.zeros_like(params["tensors"])

            iden_tensors = jnp.repeat(
                jnp.eye(D, dtype=args.dtype)[jnp.newaxis, :, :],
                N * d * Χ,
                axis=0,
            )
            iden_tensors = iden_tensors.reshape(N, d, D, D, Χ)
            for i in range(N):
                params["tensors"] = params["tensors"].at[i, :, 0, 0, :].set(bell_pair)

            params["tensors"] = params["tensors"] - iden_tensors
        else:
            # we do not want to set the variational density matrix to be exactly the identity
            # because that will leads to exploding/vanishing gradients
            # params["left_tensors"] = jnp.zeros_like(params["left_tensors"])
            # params["right_tensors"] = jnp.zeros_like(params["right_tensors"])
            # params["middle_tensors"] = jnp.zeros_like(params["middle_tensors"])

            iden_boundary_tensor = jnp.ones((d, D, Χ), dtype=args.dtype)
            iden_tensors = jnp.repeat(
                jnp.eye(D, dtype=args.dtype)[jnp.newaxis, :, :],
                (N - 2) * d * Χ,
                axis=0,
            )
            iden_tensors = iden_tensors.reshape(N - 2, d, D, D, Χ)

            params["left_tensors"] = params["left_tensors"].at[:, 0, :].set(bell_pair)
            params["right_tensors"] = params["right_tensors"].at[:, 0, :].set(bell_pair)
            for i in range(N - 2):
                params["middle_tensors"] = params["middle_tensors"].at[i, :, 0, 0, :].set(bell_pair)

            params["left_tensors"] = params["left_tensors"] - iden_boundary_tensor
            params["right_tensors"] = params["right_tensors"] - iden_boundary_tensor
            params["middle_tensors"] = params["middle_tensors"] - iden_tensors
    elif args.model == "SnakeSBDO":
        num_strs = args.num_strings_snakesbdo
        D = args.bond_dim_snakesbdo
        N = args.N
        Χ = args.kraus_dim
        d = 2
        bell_pair = jnp.diag(jnp.ones(2)) / jnp.sqrt(2)

        for idx_str in range(num_strs):
            pars = params[f"mpdo_list_{idx_str}"]
            if args.pbc:
                # pars["tensors"] = jnp.zeros_like(pars["tensors"])
                iden_tensors = jnp.repeat(
                    jnp.eye(D, dtype=args.dtype)[jnp.newaxis, :, :],
                    N * d * Χ,
                    axis=0,
                )
                iden_tensors = iden_tensors.reshape(N, d, D, D, Χ)
                for i in range(N):
                    pars["tensors"] = pars["tensors"].at[i, :, 0, 0, :].set(bell_pair)

                pars["tensors"] = pars["tensors"] - iden_tensors

            elif args.pbc == False:
                # pars["left_tensors"] = jnp.zeros_like(pars["left_tensors"])
                # pars["right_tensors"] = jnp.zeros_like(pars["right_tensors"])
                # pars["middle_tensors"] = jnp.zeros_like(pars["middle_tensors"])

                iden_boundary_tensor = jnp.ones((d, D, Χ), dtype=args.dtype)
                iden_tensors = jnp.repeat(
                    jnp.eye(D, dtype=args.dtype)[jnp.newaxis, :, :],
                    (N - 2) * d * Χ,
                    axis=0,
                )
                iden_tensors = iden_tensors.reshape(N - 2, d, D, D, Χ)

                pars["left_tensors"] = pars["left_tensors"].at[:, 0, :].set(bell_pair)
                pars["right_tensors"] = pars["right_tensors"].at[:, 0, :].set(bell_pair)
                for i in range(N - 2):
                    pars["middle_tensors"] = pars["middle_tensors"].at[i, :, 0, 0, :].set(bell_pair)

                pars["left_tensors"] = pars["left_tensors"] - iden_boundary_tensor
                pars["right_tensors"] = pars["right_tensors"] - iden_boundary_tensor
                pars["middle_tensors"] = pars["middle_tensors"] - iden_tensors
            params[f"mpdo_list_{idx_str}"] = pars

    return params


def load_from_smaller_model_pure(args, vs_parameters_old, vs_parameters_new):
    old_pars = flax.core.unfreeze(vs_parameters_old)
    new_pars = flax.core.unfreeze(vs_parameters_new)

    if args.model == "MPS":
        d = 2
        N = args.N
        D_old = args.bond_dim_mps_load_from
        D_new = args.bond_dim_mps

        param_dtype = args.dtype
        if args.pbc:
            iden_tensors_old = jnp.repeat(jnp.eye(D_old, dtype=param_dtype)[jnp.newaxis, :, :], N * d, axis=0)
            iden_tensors_old = iden_tensors_old.reshape(N, d, D_old, D_old)
            iden_tensors_new = jnp.repeat(jnp.eye(D_new, dtype=param_dtype)[jnp.newaxis, :, :], N * d, axis=0)
            iden_tensors_new = iden_tensors_new.reshape(N, d, D_new, D_new)

            tensors = np.zeros((N, d, D_new, D_new))
            tensors[:, :, :D_old, :D_old] = old_pars["tensors"] + iden_tensors_old
            new_pars["tensors"] = tensors - iden_tensors_new
        else:
            iden_boundary_tensor_old = jnp.ones((d, D_old), dtype=param_dtype)
            iden_boundary_tensor_new = jnp.ones((d, D_new), dtype=param_dtype)
            iden_tensors_old = jnp.repeat(jnp.eye(D_old, dtype=param_dtype)[jnp.newaxis, :, :], (N - 2) * d, axis=0)
            iden_tensors_old = iden_tensors_old.reshape(N - 2, d, D_old, D_old)
            iden_tensors_new = jnp.repeat(jnp.eye(D_new, dtype=param_dtype)[jnp.newaxis, :, :], (N - 2) * d, axis=0)
            iden_tensors_new = iden_tensors_new.reshape(N - 2, d, D_new, D_new)

            left_tensors, right_tensors = np.zeros((d, D_new)), np.zeros((d, D_new))
            middle_tensors = np.zeros((N - 2, d, D_new, D_new))

            left_tensors[:, :D_old] = old_pars["left_tensors"] + iden_boundary_tensor_old
            right_tensors[:, :D_old] = old_pars["right_tensors"] + iden_boundary_tensor_old
            middle_tensors[:, :, :D_old, :D_old] = old_pars["middle_tensors"] + iden_tensors_old

            new_pars["left_tensors"] = left_tensors - iden_boundary_tensor_new
            new_pars["right_tensors"] = right_tensors - iden_boundary_tensor_new
            new_pars["middle_tensors"] = middle_tensors - iden_tensors_new
    elif args.model == "LiftedSBS":
        d = 2
        N = args.N
        L = math.isqrt(N)
        D_old = args.bond_dim_liftedsbs_load_from
        D_new = args.bond_dim_liftedsbs

        param_dtype = args.dtype
        if args.pbc:
            iden_tensors_old = jnp.repeat(jnp.eye(D_old, dtype=param_dtype)[jnp.newaxis, :, :], N * d, axis=0)
            iden_tensors_old = iden_tensors_old.reshape(L, L, d, D_old, D_old)
            iden_tensors_new = jnp.repeat(jnp.eye(D_new, dtype=param_dtype)[jnp.newaxis, :, :], N * d, axis=0)
            iden_tensors_new = iden_tensors_new.reshape(L, L, d, D_new, D_new)

            tensors_horizontal = np.zeros((L, L, d, D_new, D_new))
            tensors_vertical = np.zeros((L, L, d, D_new, D_new))

            tensors_horizontal[:, :, :, :D_old, :D_old] = old_pars["sbs_horizontal"]["tensors"] + iden_tensors_old
            tensors_vertical[:, :, :, :D_old, :D_old] = old_pars["sbs_vertical"]["tensors"] + iden_tensors_old

            new_pars["sbs_horizontal"]["tensors"] = tensors_horizontal - iden_tensors_new
            new_pars["sbs_vertical"]["tensors"] = tensors_vertical - iden_tensors_new
        else:
            iden_boundary_tensor_old = jnp.ones((L, d, D_old), dtype=param_dtype)
            iden_boundary_tensor_new = jnp.ones((L, d, D_new), dtype=param_dtype)
            iden_tensors_old = jnp.repeat(jnp.eye(D_old, dtype=param_dtype)[jnp.newaxis, :, :], L * (L - 2) * d, axis=0)
            iden_tensors_old = iden_tensors_old.reshape(L, L - 2, d, D_old, D_old)
            iden_tensors_new = jnp.repeat(jnp.eye(D_new, dtype=param_dtype)[jnp.newaxis, :, :], L * (L - 2) * d, axis=0)
            iden_tensors_new = iden_tensors_new.reshape(L, L - 2, d, D_new, D_new)

            left_tensors_horizontal = np.zeros((L, d, D_new))
            right_tensors_horizontal = np.zeros((L, d, D_new))
            middle_tensors_horizontal = np.zeros((L, L - 2, d, D_new, D_new))
            left_tensors_vertical = np.zeros((L, d, D_new))
            right_tensors_vertical = np.zeros((L, d, D_new))
            middle_tensors_vertical = np.zeros((L, L - 2, d, D_new, D_new))

            left_tensors_horizontal[:, :, :D_old] = old_pars["sbs_horizontal"]["left_tensors"] + iden_boundary_tensor_old
            right_tensors_horizontal[:, :, :D_old] = old_pars["sbs_horizontal"]["right_tensors"] + iden_boundary_tensor_old
            middle_tensors_horizontal[:, :, :, :D_old, :D_old] = old_pars["sbs_horizontal"]["middle_tensors"] + iden_tensors_old
            left_tensors_vertical[:, :, :D_old] = old_pars["sbs_vertical"]["left_tensors"] + iden_boundary_tensor_old
            right_tensors_vertical[:, :, :D_old] = old_pars["sbs_vertical"]["right_tensors"] + iden_boundary_tensor_old
            middle_tensors_vertical[:, :, :, :D_old, :D_old] = old_pars["sbs_vertical"]["middle_tensors"] + iden_tensors_old

            new_pars["sbs_horizontal"]["left_tensors"] = left_tensors_horizontal - iden_boundary_tensor_new
            new_pars["sbs_horizontal"]["right_tensors"] = right_tensors_horizontal - iden_boundary_tensor_new
            new_pars["sbs_horizontal"]["middle_tensors"] = middle_tensors_horizontal - iden_tensors_new

            new_pars["sbs_vertical"]["left_tensors"] = left_tensors_vertical - iden_boundary_tensor_new
            new_pars["sbs_vertical"]["right_tensors"] = right_tensors_vertical - iden_boundary_tensor_new
            new_pars["sbs_vertical"]["middle_tensors"] = middle_tensors_vertical - iden_tensors_new

    return new_pars


def load_from_smaller_model_mixed(args, vs_parameters_old, vs_parameters_new):
    old_pars = flax.core.unfreeze(vs_parameters_old)
    new_pars = flax.core.unfreeze(vs_parameters_new)

    if args.model == "MPDO":
        d = 2
        N = args.N
        Χ = args.kraus_dim
        D_old = args.bond_dim_mpdo_load_from
        D_new = args.bond_dim_mpdo

        param_dtype = args.dtype

        if args.pbc:
            iden_tensors_old = jnp.repeat(jnp.eye(D_old, dtype=param_dtype)[jnp.newaxis, :, :], N * d * Χ, axis=0)
            iden_tensors_old = iden_tensors_old.reshape(N, d, D_old, D_old, Χ)
            iden_tensors_new = jnp.repeat(jnp.eye(D_new, dtype=param_dtype)[jnp.newaxis, :, :], N * d * Χ, axis=0)
            iden_tensors_new = iden_tensors_new.reshape(N, d, D_new, D_new, Χ)

            tensors = np.zeros((N, d, D_new, D_new, Χ))
            tensors[:, :, :D_old, :D_old, :] = old_pars["tensors"] + iden_tensors_old
            new_pars["tensors"] = tensors - iden_tensors_new
        else:
            iden_boundary_tensor_old = jnp.ones((d, D_old, Χ), dtype=param_dtype)
            iden_boundary_tensor_new = jnp.ones((d, D_new, Χ), dtype=param_dtype)
            iden_tensors_old = jnp.repeat(jnp.eye(D_old, dtype=param_dtype)[jnp.newaxis, :, :], (N - 2) * d * Χ, axis=0)
            iden_tensors_old = iden_tensors_old.reshape(N - 2, d, D_old, D_old, Χ)
            iden_tensors_new = jnp.repeat(jnp.eye(D_new, dtype=param_dtype)[jnp.newaxis, :, :], (N - 2) * d * Χ, axis=0)
            iden_tensors_new = iden_tensors_new.reshape(N - 2, d, D_new, D_new, Χ)

            left_tensors, right_tensors = np.zeros((d, D_new, Χ)), np.zeros((d, D_new, Χ))
            middle_tensors = np.zeros((N - 2, d, D_new, D_new, Χ))

            left_tensors[:, :D_old, :] = old_pars["left_tensors"] + iden_boundary_tensor_old
            right_tensors[:, :D_old, :] = old_pars["right_tensors"] + iden_boundary_tensor_old
            middle_tensors[:, :, :D_old, :D_old, :] = old_pars["middle_tensors"] + iden_tensors_old

            new_pars["left_tensors"] = left_tensors - iden_boundary_tensor_new
            new_pars["right_tensors"] = right_tensors - iden_boundary_tensor_new
            new_pars["middle_tensors"] = middle_tensors - iden_tensors_new
    elif args.model == "LiftedSBDO":
        d = 2
        N = args.N
        L = math.isqrt(N)
        Χ = args.kraus_dim
        D_old = args.bond_dim_liftedsbdo_load_from
        D_new = args.bond_dim_liftedsbdo

        param_dtype = args.dtype
        if args.pbc:
            iden_tensors_old = jnp.repeat(jnp.eye(D_old, dtype=param_dtype)[jnp.newaxis, :, :], N * d * Χ, axis=0)
            iden_tensors_old = iden_tensors_old.reshape(L, L, d, D_old, D_old, Χ)
            iden_tensors_new = jnp.repeat(jnp.eye(D_new, dtype=param_dtype)[jnp.newaxis, :, :], N * d * Χ, axis=0)
            iden_tensors_new = iden_tensors_new.reshape(L, L, d, D_new, D_new, Χ)

            tensors_horizontal = np.zeros((L, L, d, D_new, D_new, Χ))
            tensors_vertical = np.zeros((L, L, d, D_new, D_new, Χ))

            tensors_horizontal[:, :, :, :D_old, :D_old, :] = old_pars["sbdo_horizontal"]["tensors"] + iden_tensors_old
            tensors_vertical[:, :, :, :D_old, :D_old, :] = old_pars["sbdo_vertical"]["tensors"] + iden_tensors_old
            new_pars["sbdo_horizontal"]["tensors"] = tensors_horizontal - iden_tensors_new
            new_pars["sbdo_vertical"]["tensors"] = tensors_vertical - iden_tensors_new
        else:
            iden_boundary_tensor_old = jnp.ones((L, d, D_old, Χ), dtype=param_dtype)
            iden_boundary_tensor_new = jnp.ones((L, d, D_new, Χ), dtype=param_dtype)
            iden_tensors_old = jnp.repeat(jnp.eye(D_old, dtype=param_dtype)[jnp.newaxis, :, :], L * (L - 2) * d * Χ, axis=0)
            iden_tensors_old = iden_tensors_old.reshape(L, L - 2, d, D_old, D_old, Χ)
            iden_tensors_new = jnp.repeat(jnp.eye(D_new, dtype=param_dtype)[jnp.newaxis, :, :], L * (L - 2) * d * Χ, axis=0)
            iden_tensors_new = iden_tensors_new.reshape(L, L - 2, d, D_new, D_new, Χ)

            left_tensors_horizontal = np.zeros((L, d, D_new, Χ))
            right_tensors_horizontal = np.zeros((L, d, D_new, Χ))
            middle_tensors_horizontal = np.zeros((L, L - 2, d, D_new, D_new, Χ))
            left_tensors_vertical = np.zeros((L, d, D_new, Χ))
            right_tensors_vertical = np.zeros((L, d, D_new, Χ))
            middle_tensors_vertical = np.zeros((L, L - 2, d, D_new, D_new, Χ))

            left_tensors_horizontal[:, :, :D_old, :] = old_pars["sbdo_horizontal"]["left_tensors"] + iden_boundary_tensor_old
            right_tensors_horizontal[:, :, :D_old, :] = old_pars["sbdo_horizontal"]["right_tensors"] + iden_boundary_tensor_old
            middle_tensors_horizontal[:, :, :, :D_old, :D_old, :] = old_pars["sbdo_horizontal"]["middle_tensors"] + iden_tensors_old
            left_tensors_vertical[:, :, :D_old, :] = old_pars["sbdo_vertical"]["left_tensors"] + iden_boundary_tensor_old
            right_tensors_vertical[:, :, :D_old, :] = old_pars["sbdo_vertical"]["right_tensors"] + iden_boundary_tensor_old
            middle_tensors_vertical[:, :, :, :D_old, :D_old, :] = old_pars["sbdo_vertical"]["middle_tensors"] + iden_tensors_old

            new_pars["sbdo_horizontal"]["left_tensors"] = left_tensors_horizontal - iden_boundary_tensor_new
            new_pars["sbdo_horizontal"]["right_tensors"] = right_tensors_horizontal - iden_boundary_tensor_new
            new_pars["sbdo_horizontal"]["middle_tensors"] = middle_tensors_horizontal - iden_tensors_new
            new_pars["sbdo_vertical"]["left_tensors"] = left_tensors_vertical - iden_boundary_tensor_new
            new_pars["sbdo_vertical"]["right_tensors"] = right_tensors_vertical - iden_boundary_tensor_new
            new_pars["sbdo_vertical"]["middle_tensors"] = middle_tensors_vertical - iden_tensors_new

    return new_pars
