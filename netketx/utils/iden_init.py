import flax
import jax.numpy as jnp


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

    return params
