from math import isqrt

import flax
import jax.numpy as jnp
import numpy as np


def traverse_dict(d, parent_key=""):
    from jax import Array

    for key, value in d.items():
        full_key = f"{parent_key}.{key}" if parent_key else key
        if isinstance(value, (dict, flax.core.FrozenDict)):
            traverse_dict(value, full_key)
        elif isinstance(value, Array):
            print(f"{full_key}: {value.shape}")


def _identity(D, shape, dtype, n_dim):
    # Four legs are grouped as (north, west) and (south, east). A border
    # has a spectator leg before its two identity legs.
    width = D**2 if n_dim == 4 else D
    eye = jnp.eye(width, dtype=dtype).reshape((D,) * (4 if n_dim == 4 else 2))
    return jnp.broadcast_to(eye, (*shape, *(D,) * n_dim))


def create_iden_tensors_pure(D_old, D_new, shape, param_dtype, n_dim=2):
    return tuple(_identity(D, shape, param_dtype, n_dim) for D in (D_old, D_new))


def create_iden_tensors_mixed(D_old, D_new, Χ, shape, param_dtype, n_dim=2):
    # MPDO and PEPDO add a flattened repeated-eye offset and then move
    # the Kraus dimension by reshape. Match that legacy offset exactly.
    return tuple(
        _identity(D, (*shape, Χ), param_dtype, n_dim).reshape(*shape, *(D,) * n_dim, Χ)
        for D in (D_old, D_new)
    )


def identity_initializer(args, vs_parameters):
    params = flax.core.copy(vs_parameters, {})
    param_dtype = args.dtype

    if args.model == "NDM":
        N = args.N
        params["Mixed"]["Symm"]["kernel"] = (
            params["Mixed"]["Symm"]["kernel"].at[0:N, 0:N].set(jnp.pi * jnp.eye(N) / 2)
        )
        params["Mixed"]["ASymm"]["kernel"] = (
            params["Mixed"]["ASymm"]["kernel"].at[0:N, 0:N].set(jnp.pi * jnp.eye(N) / 2)
        )
    elif args.model == "MPDO":
        d = 2
        D = args.bond_dim_mpdo
        N = args.N
        Χ = args.kraus_dim
        bell_pair = jnp.diag(jnp.ones(2)) / jnp.sqrt(2)
        # we do not want to set the variational density matrix to be exactly the identity
        # because that will leads to exploding/vanishing gradients
        if args.pbc:
            iden_tensors, _ = create_iden_tensors_mixed(D, D, Χ, (N, d), param_dtype)

            for i in range(N):
                params["tensors"] = params["tensors"].at[i, :, 0, 0, :].set(bell_pair)

            params["tensors"] = params["tensors"] - iden_tensors
        else:
            iden_boundary_tensor = jnp.ones((d, D, Χ), dtype=param_dtype)
            iden_middle_tensors, _ = create_iden_tensors_mixed(
                D, D, Χ, (N - 2, d), param_dtype
            )

            params["left_tensors"] = params["left_tensors"].at[:, 0, :].set(bell_pair)
            params["right_tensors"] = params["right_tensors"].at[:, 0, :].set(bell_pair)
            for i in range(N - 2):
                params["middle_tensors"] = (
                    params["middle_tensors"].at[i, :, 0, 0, :].set(bell_pair)
                )

            params["left_tensors"] = params["left_tensors"] - iden_boundary_tensor
            params["right_tensors"] = params["right_tensors"] - iden_boundary_tensor
            params["middle_tensors"] = params["middle_tensors"] - iden_middle_tensors
    elif args.model == "SnakeSBDO":
        num_strings = args.num_strings_snakesbdo
        D = args.bond_dim_snakesbdo
        N = args.N
        Χ = args.kraus_dim
        d = 2
        bell_pair = jnp.diag(jnp.ones(2)) / jnp.sqrt(2)

        for idx_str in range(num_strings):
            pars = params[f"mpdo_list_{idx_str}"]
            if args.pbc:
                iden_tensors, _ = create_iden_tensors_mixed(
                    D, D, Χ, (N, d), param_dtype
                )
                for i in range(N):
                    pars["tensors"] = pars["tensors"].at[i, :, 0, 0, :].set(bell_pair)

                pars["tensors"] = pars["tensors"] - iden_tensors
            else:
                iden_middle_tensors, _ = create_iden_tensors_mixed(
                    D, D, Χ, (N - 2, d), param_dtype
                )

                pars["left_tensors"] = pars["left_tensors"].at[:, 0, :].set(bell_pair)
                pars["right_tensors"] = pars["right_tensors"].at[:, 0, :].set(bell_pair)
                for i in range(N - 2):
                    pars["middle_tensors"] = (
                        pars["middle_tensors"].at[i, :, 0, 0, :].set(bell_pair)
                    )

                pars["left_tensors"] = pars["left_tensors"] - iden_boundary_tensor
                pars["right_tensors"] = pars["right_tensors"] - iden_boundary_tensor
                pars["middle_tensors"] = pars["middle_tensors"] - iden_middle_tensors
            params[f"mpdo_list_{idx_str}"] = pars
    elif args.model == "LiftedSBDO":
        N = args.N
        L = isqrt(N)
        D = args.bond_dim_liftedsbdo
        Χ = args.kraus_dim
        d = 2
        bell_pair = jnp.diag(jnp.ones(2)) / jnp.sqrt(2)

        for key in ["sbdo_horizontal", "sbdo_vertical"]:
            pars = params[key]
            if args.pbc:
                iden_tensors, _ = create_iden_tensors_mixed(
                    D, D, Χ, (L, L, d), param_dtype
                )
                for i in range(L):
                    for j in range(L):
                        pars["tensors"] = (
                            pars["tensors"].at[i, j, :, 0, 0, :].set(bell_pair)
                        )

                pars["tensors"] = pars["tensors"] - iden_tensors
            else:
                iden_middle_tensors, _ = create_iden_tensors_mixed(
                    D, D, Χ, (L, L - 2, d), param_dtype
                )
                iden_boundary_tensor = jnp.ones((L, d, D, Χ), dtype=param_dtype)
                for i in range(L):
                    pars["left_tensors"] = (
                        pars["left_tensors"].at[i, :, 0, :].set(bell_pair)
                    )
                    pars["right_tensors"] = (
                        pars["right_tensors"].at[i, :, 0, :].set(bell_pair)
                    )
                for i in range(L):
                    for j in range(L - 2):
                        pars["middle_tensors"] = (
                            pars["middle_tensors"].at[i, j, :, 0, 0, :].set(bell_pair)
                        )

                pars["left_tensors"] = pars["left_tensors"] - iden_boundary_tensor
                pars["right_tensors"] = pars["right_tensors"] - iden_boundary_tensor
                pars["middle_tensors"] = pars["middle_tensors"] - iden_middle_tensors
            params[key] = pars
    elif args.model in ("PEPDO", "PEPDOExact"):
        N = args.N
        L = isqrt(N)
        Χ = args.kraus_dim
        d = 2
        bell_pair = jnp.diag(jnp.ones(2)) / jnp.sqrt(2)
        if args.model == "PEPDO":
            D = args.bond_dim_pepdo
        elif args.model == "PEPDOExact":
            D = args.bond_dim_pepdo_exact

        iden_corner, _ = create_iden_tensors_mixed(D, D, Χ, (d,), param_dtype, n_dim=2)
        iden_border, _ = create_iden_tensors_mixed(
            D, D, Χ, (L - 2, d), param_dtype, n_dim=3
        )
        iden_grid, _ = create_iden_tensors_mixed(
            D, D, Χ, (L - 2, L - 2, d), param_dtype, n_dim=4
        )

        # init corner
        for key in ["left_up", "left_dn", "right_up", "right_dn"]:
            params[f"{key}_corner"] = (
                params[f"{key}_corner"].at[:, 0, 0, :].set(bell_pair)
            )
            params[f"{key}_corner"] -= iden_corner

        # init border
        for key in ["left", "right", "up", "dn"]:
            for i in range(L - 2):
                params[f"{key}_border"] = (
                    params[f"{key}_border"].at[i, :, 0, 0, 0, :].set(bell_pair)
                )
            params[f"{key}_border"] -= iden_border

        for i in range(L - 2):
            for j in range(L - 2):
                params["grid"] = (
                    params["grid"].at[i, j, :, 0, 0, 0, 0, :].set(bell_pair)
                )
        params["grid"] -= iden_grid

    return params


def load_from_smaller_model_pure(args, vs_parameters_old, vs_parameters_new):
    old_pars = flax.core.copy(vs_parameters_old, {})
    new_pars = flax.core.copy(vs_parameters_new, {})
    param_dtype = args.dtype
    N = args.N
    d = 2
    std = 1e-3
    if args.model == "RBM":
        n_hidden_old = old_pars["Dense"]["kernel"].shape[1]

        kernel = np.zeros(new_pars["Dense"]["kernel"].shape, dtype=param_dtype)
        kernel += np.random.normal(scale=std, size=kernel.shape)
        kernel[:, :n_hidden_old] = old_pars["Dense"]["kernel"]
        new_pars["Dense"]["kernel"] = kernel

        if args.use_hidden_bias:
            hidden_bias = np.zeros(new_pars["Dense"]["bias"].shape, dtype=param_dtype)
            hidden_bias += np.random.normal(scale=std, size=hidden_bias.shape)
            hidden_bias[:n_hidden_old] = old_pars["Dense"]["bias"]
            new_pars["Dense"]["bias"] = hidden_bias
        if args.use_visible_bias:
            new_pars["visible_bias"] = old_pars["visible_bias"]
    elif args.model == "MPS":
        D_old = args.bond_dim_mps_load_from
        D_new = args.bond_dim_mps

        if args.pbc:
            iden_tensors_old, iden_tensors_new = create_iden_tensors_pure(
                D_old, D_new, (N, d), param_dtype
            )

            tensors = np.random.normal(scale=std, size=(N, d, D_new, D_new))

            tensors[:, :, :D_old, :D_old] = old_pars["tensors"] + iden_tensors_old
            new_pars["tensors"] = tensors - iden_tensors_new
        else:
            iden_boundary_old = jnp.ones((d, D_old), dtype=param_dtype)
            iden_boundary_new = jnp.ones((d, D_new), dtype=param_dtype)
            iden_middle_tensors_old, iden_middle_tensors_new = create_iden_tensors_pure(
                D_old, D_new, (N - 2, d), param_dtype
            )

            left_tensors = np.random.normal(scale=std, size=(d, D_new))
            right_tensors = np.random.normal(scale=std, size=(d, D_new))
            middle_tensors = np.random.normal(scale=std, size=(N - 2, d, D_new, D_new))

            left_tensors[:, :D_old] = old_pars["left_tensors"] + iden_boundary_old
            right_tensors[:, :D_old] = old_pars["right_tensors"] + iden_boundary_old
            middle_tensors[:, :, :D_old, :D_old] = (
                old_pars["middle_tensors"] + iden_middle_tensors_old
            )

            new_pars["left_tensors"] = left_tensors - iden_boundary_new
            new_pars["right_tensors"] = right_tensors - iden_boundary_new
            new_pars["middle_tensors"] = middle_tensors - iden_middle_tensors_new
    elif args.model == "SnakeSBS":
        num_strings = args.num_strings_snakesbs
        D_old = args.bond_dim_snakesbs_load_from
        D_new = args.bond_dim_snakesbs

        for idx_str in range(num_strings):
            old_pars_idx = old_pars[f"mps_list_{idx_str}"]
            new_pars_idx = new_pars[f"mps_list_{idx_str}"]

            if args.pbc:
                iden_tensors_old, iden_tensors_new = create_iden_tensors_pure(
                    D_old, D_new, (N, d), param_dtype
                )

                tensors = np.random.normal(scale=std, size=(N, d, D_new, D_new))

                tensors[:, :, :D_old, :D_old] = old_pars["tensors"] + iden_tensors_old
                new_pars_idx["tensors"] = tensors - iden_tensors_new
            else:
                iden_boundary_old = jnp.ones((d, D_old), dtype=param_dtype)
                iden_boundary_new = jnp.ones((d, D_new), dtype=param_dtype)
                iden_middle_tensors_old, iden_middle_tensors_new = (
                    create_iden_tensors_pure(D_old, D_new, (N - 2, d), param_dtype)
                )

                left_tensors = np.random.normal(scale=std, size=(d, D_new))
                right_tensors = np.random.normal(scale=std, size=(d, D_new))
                middle_tensors = np.random.normal(
                    scale=std, size=(N - 2, d, D_new, D_new)
                )

                left_tensors[:, :D_old] = (
                    old_pars_idx["left_tensors"] + iden_boundary_old
                )
                right_tensors[:, :D_old] = (
                    old_pars_idx["right_tensors"] + iden_boundary_old
                )
                middle_tensors[:, :, :D_old, :D_old] = (
                    old_pars_idx["middle_tensors"] + iden_middle_tensors_old
                )

                new_pars_idx["left_tensors"] = left_tensors - iden_boundary_new
                new_pars_idx["right_tensors"] = right_tensors - iden_boundary_new
                new_pars_idx["middle_tensors"] = (
                    middle_tensors - iden_middle_tensors_new
                )
            new_pars[f"mps_list_{idx_str}"] = new_pars_idx
    elif args.model == "LiftedSBS":
        L = isqrt(N)
        D_old = args.bond_dim_liftedsbs_load_from
        D_new = args.bond_dim_liftedsbs

        for key in ["sbs_horizontal", "sbs_vertical"]:
            old_pars_key = old_pars[key]
            new_pars_key = new_pars[key]

            if args.pbc:
                iden_tensors_old, iden_tensors_new = create_iden_tensors_pure(
                    D_old, D_new, (L, L, d), param_dtype
                )

                tensors = np.random.normal(scale=std, size=(L, L, d, D_new, D_new))

                tensors[:, :, :, :D_old, :D_old] = (
                    old_pars_key["tensors"] + iden_tensors_old
                )
                new_pars_key["tensors"] = tensors - iden_tensors_new
            else:
                iden_boundary_old = jnp.ones((L, d, D_old), dtype=param_dtype)
                iden_boundary_new = jnp.ones((L, d, D_new), dtype=param_dtype)
                iden_middle_tensors_old, iden_middle_tensors_new = (
                    create_iden_tensors_pure(D_old, D_new, (L, L - 2, d), param_dtype)
                )

                left_tensors = np.random.normal(scale=std, size=(L, d, D_new))
                right_tensors = np.random.normal(scale=std, size=(L, d, D_new))
                middle_tensors = np.random.normal(
                    scale=std, size=(L, L - 2, d, D_new, D_new)
                )

                left_tensors[:, :, :D_old] = (
                    old_pars_key["left_tensors"] + iden_boundary_old
                )
                right_tensors[:, :, :D_old] = (
                    old_pars_key["right_tensors"] + iden_boundary_old
                )
                middle_tensors[:, :, :, :D_old, :D_old] = (
                    old_pars_key["middle_tensors"] + iden_middle_tensors_old
                )

                new_pars_key["left_tensors"] = left_tensors - iden_boundary_new
                new_pars_key["right_tensors"] = right_tensors - iden_boundary_new
                new_pars_key["middle_tensors"] = (
                    middle_tensors - iden_middle_tensors_new
                )

            new_pars[key] = new_pars_key
    elif args.model == "PEPS" or args.model == "PEPSExact":
        if args.model == "PEPS":
            D_old = args.bond_dim_peps_load_from
            D_new = args.bond_dim_peps
        elif args.model == "PEPSExact":
            D_old = args.bond_dim_pepsexact_load_from
            D_new = args.bond_dim_pepsexact
        print(f"D_old = {D_old}, D_new = {D_new}")
        L = isqrt(N)

        iden_corner_old, iden_corner_new = create_iden_tensors_pure(
            D_old, D_new, (d,), param_dtype, n_dim=2
        )
        iden_border_old, iden_border_new = create_iden_tensors_pure(
            D_old, D_new, (L - 2, d), param_dtype, n_dim=3
        )
        iden_grid_old, iden_grid_new = create_iden_tensors_pure(
            D_old, D_new, (L - 2, L - 2, d), param_dtype, n_dim=4
        )

        corner_names = [
            "left_up_corner",
            "right_up_corner",
            "left_dn_corner",
            "right_dn_corner",
        ]
        border_names = ["up_border", "dn_border", "left_border", "right_border"]

        corner_shape_new = (d, D_new, D_new)
        border_shape_new = (L - 2, d, D_new, D_new, D_new)

        # Handle corners
        for corner_name in corner_names:
            corner = np.random.normal(scale=std, size=corner_shape_new)
            corner[:, :D_old, :D_old] = old_pars[corner_name] + iden_corner_old
            new_pars[corner_name] = corner - iden_corner_new

        # Handle borders
        for border_name in border_names:
            border = np.random.normal(scale=std, size=border_shape_new)
            border[:, :, :D_old, :D_old, :D_old] = (
                old_pars[border_name] + iden_border_old
            )
            new_pars[border_name] = border - iden_border_new

        grid_shape_new = (L - 2, L - 2, d, D_new, D_new, D_new, D_new)
        grid = np.random.normal(scale=std, size=grid_shape_new)
        grid[:, :, :, :D_old, :D_old, :D_old, :D_old] = old_pars["grid"] + iden_grid_old
        new_pars["grid"] = grid - iden_grid_new

    return new_pars


def load_from_smaller_model_mixed(args, vs_parameters_old, vs_parameters_new):
    old_pars = flax.core.copy(vs_parameters_old, {})
    new_pars = flax.core.copy(vs_parameters_new, {})
    param_dtype = args.dtype
    d = 2
    N = args.N
    Χ = args.kraus_dim
    std = 1e-3
    if args.model == "NDM":
        n_hidden_alpha_old = old_pars["PureSymm"]["Dense"]["kernel"].shape[1]
        n_hidden_beta_old = old_pars["Mixed"]["Symm"]["kernel"].shape[1]

        Mixed_ASymm_kernel = np.random.normal(
            scale=std, size=new_pars["Mixed"]["ASymm"]["kernel"].shape
        )
        Mixed_Symm_kernel = np.random.normal(
            scale=std, size=new_pars["Mixed"]["Symm"]["kernel"].shape
        )

        Mixed_ASymm_kernel[:, :n_hidden_beta_old] = old_pars["Mixed"]["ASymm"]["kernel"]
        Mixed_Symm_kernel[:, :n_hidden_beta_old] = old_pars["Mixed"]["Symm"]["kernel"]

        new_pars["Mixed"]["ASymm"]["kernel"] = Mixed_ASymm_kernel
        new_pars["Mixed"]["Symm"]["kernel"] = Mixed_Symm_kernel

        PureASymm_Dense_kernel = np.random.normal(
            scale=std, size=new_pars["PureASymm"]["Dense"]["kernel"].shape
        )
        PureSymm_Dense_kernel = np.random.normal(
            scale=std, size=new_pars["PureSymm"]["Dense"]["kernel"].shape
        )

        PureASymm_Dense_kernel[:, :n_hidden_alpha_old] = old_pars["PureASymm"]["Dense"][
            "kernel"
        ]
        PureSymm_Dense_kernel[:, :n_hidden_alpha_old] = old_pars["PureSymm"]["Dense"][
            "kernel"
        ]
        new_pars["PureASymm"]["Dense"]["kernel"] = PureASymm_Dense_kernel
        new_pars["PureSymm"]["Dense"]["kernel"] = PureSymm_Dense_kernel

        if args.use_ancilla_bias:
            Mixed_bias = np.random.normal(
                scale=std, size=new_pars["Mixed"]["bias"].shape
            )
            Mixed_bias[:n_hidden_beta_old] = old_pars["Mixed"]["bias"]
            new_pars["Mixed"]["bias"] = Mixed_bias

        if args.use_hidden_bias:
            PureASymm_Dense_bias = np.random.normal(
                scale=std, size=new_pars["PureASymm"]["Dense"]["bias"].shape
            )
            PureSymm_Dense_bias = np.random.normal(
                scale=std, size=new_pars["PureSymm"]["Dense"]["bias"].shape
            )

            PureASymm_Dense_bias[:n_hidden_alpha_old] = old_pars["PureASymm"]["Dense"][
                "bias"
            ]
            PureSymm_Dense_bias[:n_hidden_alpha_old] = old_pars["PureSymm"]["Dense"][
                "bias"
            ]

            new_pars["PureASymm"]["Dense"]["bias"] = PureASymm_Dense_bias
            new_pars["PureSymm"]["Dense"]["bias"] = PureSymm_Dense_bias

        if args.use_visible_bias:
            PureASymm_visible_bias = old_pars["PureASymm"]["visible_bias"]
            PureSymm_visible_bias = old_pars["PureSymm"]["visible_bias"]

            new_pars["PureASymm"]["visible_bias"] = PureASymm_visible_bias
            new_pars["PureSymm"]["visible_bias"] = PureSymm_visible_bias
    elif args.model == "MPDO":
        D_old = args.bond_dim_mpdo_load_from
        D_new = args.bond_dim_mpdo

        if args.pbc:
            iden_tensors_old, iden_tensors_new = create_iden_tensors_mixed(
                D_old, D_new, Χ, (N, d), param_dtype
            )

            tensors = np.random.normal(scale=std, size=(N, d, D_new, D_new, Χ))

            tensors[:, :, :D_old, :D_old, :] = old_pars["tensors"] + iden_tensors_old

            new_pars["tensors"] = tensors - iden_tensors_new
        else:
            iden_boundary_old = jnp.ones((d, D_old, Χ), dtype=param_dtype)
            iden_boundary_new = jnp.ones((d, D_new, Χ), dtype=param_dtype)
            iden_middle_tensors_old, iden_middle_tensors_new = (
                create_iden_tensors_mixed(D_old, D_new, Χ, (N - 2, d), param_dtype)
            )

            left_tensors = np.random.normal(scale=std, size=(d, D_new, Χ))
            right_tensors = np.random.normal(scale=std, size=(d, D_new, Χ))
            middle_tensors = np.random.normal(
                scale=std, size=(N - 2, d, D_new, D_new, Χ)
            )

            left_tensors[:, :D_old, :] = old_pars["left_tensors"] + iden_boundary_old
            right_tensors[:, :D_old, :] = old_pars["right_tensors"] + iden_boundary_old
            middle_tensors[:, :, :D_old, :D_old, :] = (
                old_pars["middle_tensors"] + iden_middle_tensors_old
            )

            new_pars["left_tensors"] = left_tensors - iden_boundary_new
            new_pars["right_tensors"] = right_tensors - iden_boundary_new
            new_pars["middle_tensors"] = middle_tensors - iden_middle_tensors_new
    elif args.model == "SnakeSBDO":
        num_strings = args.num_strings_snakesbdo
        D_old = args.bond_dim_snakesbdo_load_from
        D_new = args.bond_dim_snakesbdo

        for idx_str in range(num_strings):
            old_pars_idx = old_pars[f"mpdo_list_{idx_str}"]
            new_pars_idx = new_pars[f"mpdo_list_{idx_str}"]

            if args.pbc:
                iden_tensors_old, iden_tensors_new = create_iden_tensors_mixed(
                    D_old, D_new, Χ, (N, d), param_dtype
                )

                tensors = np.random.normal(scale=std, size=(N, d, D_new, D_new, Χ))

                tensors[:, :, :D_old, :D_old, :] = (
                    old_pars_idx["tensors"] + iden_tensors_old
                )
                new_pars_idx["tensors"] = tensors - iden_tensors_new
            else:
                iden_boundary_old = jnp.ones((d, D_old, Χ), dtype=param_dtype)
                iden_boundary_new = jnp.ones((d, D_new, Χ), dtype=param_dtype)
                iden_middle_tensors_old, iden_middle_tensors_new = (
                    create_iden_tensors_mixed(D_old, D_new, Χ, (N - 2, d), param_dtype)
                )

                left_tensors = np.random.normal(scale=std, size=(d, D_new, Χ))
                right_tensors = np.random.normal(scale=std, size=(d, D_new, Χ))
                middle_tensors = np.random.normal(
                    scale=std, size=(N - 2, d, D_new, D_new, Χ)
                )

                left_tensors[:, :D_old, :] = (
                    old_pars_idx["left_tensors"] + iden_boundary_old
                )
                right_tensors[:, :D_old, :] = (
                    old_pars_idx["right_tensors"] + iden_boundary_old
                )
                middle_tensors[:, :, :D_old, :D_old, :] = (
                    old_pars_idx["middle_tensors"] + iden_middle_tensors_old
                )

                new_pars_idx["left_tensors"] = left_tensors - iden_boundary_new
                new_pars_idx["right_tensors"] = right_tensors - iden_boundary_new
                new_pars_idx["middle_tensors"] = (
                    middle_tensors - iden_middle_tensors_new
                )

            new_pars[f"mpdo_list_{idx_str}"] = new_pars_idx
    elif args.model == "LiftedSBDO":
        L = isqrt(N)
        D_old = args.bond_dim_liftedsbdo_load_from
        D_new = args.bond_dim_liftedsbdo

        for key in ["sbdo_horizontal", "sbdo_vertical"]:
            old_pars_key = old_pars[key]
            new_pars_key = new_pars[key]

            if args.pbc:
                iden_tensors_old, iden_tensors_new = create_iden_tensors_mixed(
                    D_old, D_new, Χ, (L, L, d), param_dtype
                )

                tensors = np.random.normal(scale=std, size=(L, L, d, D_new, D_new, Χ))

                tensors[:, :, :, :D_old, :D_old, :] = (
                    old_pars_key["tensors"] + iden_tensors_old
                )
                new_pars_key["tensors"] = tensors - iden_tensors_new
            else:
                iden_boundary_old = jnp.ones((L, d, D_old, Χ), dtype=param_dtype)
                iden_boundary_new = jnp.ones((L, d, D_new, Χ), dtype=param_dtype)
                iden_middle_tensors_old, iden_middle_tensors_new = (
                    create_iden_tensors_mixed(
                        D_old, D_new, Χ, (L, L - 2, d), param_dtype
                    )
                )

                left_tensors = np.random.normal(scale=std, size=(L, d, D_new, Χ))
                right_tensors = np.random.normal(scale=std, size=(L, d, D_new, Χ))
                middle_tensors = np.random.normal(
                    scale=std, size=(L, L - 2, d, D_new, D_new, Χ)
                )

                left_tensors[:, :, :D_old, :] = (
                    old_pars_key["left_tensors"] + iden_boundary_old
                )
                right_tensors[:, :, :D_old, :] = (
                    old_pars_key["right_tensors"] + iden_boundary_old
                )
                middle_tensors[:, :, :, :D_old, :D_old, :] = (
                    old_pars_key["middle_tensors"] + iden_middle_tensors_old
                )

                new_pars_key["left_tensors"] = left_tensors - iden_boundary_new
                new_pars_key["right_tensors"] = right_tensors - iden_boundary_new
                new_pars_key["middle_tensors"] = (
                    middle_tensors - iden_middle_tensors_new
                )

            new_pars[key] = new_pars_key

    elif args.model in ("PEPDO", "PEPDOExact"):
        L = isqrt(N)
        if args.model == "PEPDO":
            D_old = args.bond_dim_pepdo_load_from
            D_new = args.bond_dim_pepdo
        elif args.model == "PEPDOExact":
            D_old = args.bond_dim_pepdo_exact_load_from
            D_new = args.bond_dim_pepdo_exact

        iden_corner_old, iden_corner_new = create_iden_tensors_mixed(
            D_old, D_new, Χ, (d,), param_dtype, n_dim=2
        )
        iden_border_old, iden_border_new = create_iden_tensors_mixed(
            D_old, D_new, Χ, (L - 2, d), param_dtype, n_dim=3
        )
        iden_grid_old, iden_grid_new = create_iden_tensors_mixed(
            D_old, D_new, Χ, (L - 2, L - 2, d), param_dtype, n_dim=4
        )

        corner_names = [
            "left_up_corner",
            "right_up_corner",
            "left_dn_corner",
            "right_dn_corner",
        ]
        border_names = ["up_border", "dn_border", "left_border", "right_border"]

        corner_shape_new = (d, D_new, D_new, Χ)
        border_shape_new = (L - 2, d, D_new, D_new, D_new, Χ)

        # Handle corners
        for corner_name in corner_names:
            corner = np.random.normal(scale=std, size=corner_shape_new)
            corner[:, :D_old, :D_old, :] = old_pars[corner_name] + iden_corner_old
            new_pars[corner_name] = corner - iden_corner_new

        # Handle borders
        for border_name in border_names:
            border = np.random.normal(scale=std, size=border_shape_new)
            border[:, :, :D_old, :D_old, :D_old, :] = (
                old_pars[border_name] + iden_border_old
            )
            new_pars[border_name] = border - iden_border_new

        grid_shape_new = (L - 2, L - 2, d, D_new, D_new, D_new, D_new, Χ)
        grid = np.random.normal(scale=std, size=grid_shape_new)
        grid[:, :, :, :D_old, :D_old, :D_old, :D_old, :] = (
            old_pars["grid"] + iden_grid_old
        )
        new_pars["grid"] = grid - iden_grid_new

    return new_pars
