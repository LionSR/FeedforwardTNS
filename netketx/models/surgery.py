"""Parameter surgery on trained tensor networks and neural density matrices.

``identity_start`` moves a fresh density operator close to the maximally mixed
state and ``enlarge`` embeds a trained smaller model (bond dimension or hidden
density) into a larger one.

Tensor-network parameters are stored relative to a fixed reference point,
``netketx.models._chain.identity_offset`` (ones for open-chain boundary
vectors), so both functions work on ``stored + reference`` and subtract the
reference of the target shape again.
"""

from collections.abc import Mapping
from functools import reduce
from operator import getitem
from typing import Any

import flax
import jax.numpy as jnp
import numpy as np

from netketx.models._chain import identity_offset
from netketx.models.backflow import site_reference

type Params = Mapping[str, Any]
type Path = tuple[str, ...]

_PAD_STD = 1e-3
"""Standard deviation of the noise in the entries a smaller model lacks."""

_CHAIN = {
    False: {"left_tensors": 1, "right_tensors": 1, "middle_tensors": 2},
    True: {"tensors": 2},
}
_PEPS = {
    **{f"{c}_corner": 2 for c in ("left_up", "right_up", "left_dn", "right_dn")},
    **{f"{b}_border": 3 for b in ("up", "dn", "left", "right")},
    "grid": 4,
}
"""Number of bond legs of each site tensor, in the legacy noise-drawing order."""

_PURE_RBM = ("PureASymm", "PureSymm")


def _get(tree, path: Path):
    return reduce(getitem, path, tree)


def _set(tree, path: Path, value) -> None:
    _get(tree, path[:-1])[path[-1]] = value


def _reference(shape, legs: int, D: int, dtype):
    match legs:
        case 0:
            return 0
        case 1:
            return jnp.ones(shape, dtype)
        case 4:
            # The bulk PEPS tensor groups (north, west) against (south, east).
            return identity_offset(shape, D * D, dtype)
        case _:
            return identity_offset(shape, D, dtype)


def _embed(old, new, old_reference, new_reference):
    """``new`` with noise everywhere but ``old`` in its leading block, as tensors.

    The references turn stored parameters into tensors and back: the entries
    the smaller model lacks become noise around zero, whatever they are stored
    relative to.
    """
    out = np.random.normal(scale=_PAD_STD, size=new.shape).astype(new.dtype)
    out[tuple(map(slice, old.shape))] = old + old_reference
    return jnp.asarray(out - new_reference)


def _tensor_layout(
    model: str, *, pbc: bool, num_strings: int | None, params: Params
) -> list[tuple[Path, int]]:
    """(path, bond legs) of every stored site tensor of a tensor-network model."""
    match model:
        case "MPS" | "MPDO":
            groups, layout = [()], _CHAIN[pbc]
        case "SnakeSBS" | "SnakeSBDO":
            if num_strings is None:
                raise ValueError(f"{model} needs num_strings")
            prefix = "mps_list" if model == "SnakeSBS" else "mpdo_list"
            groups = [(f"{prefix}_{i}",) for i in range(num_strings)]
            layout = _CHAIN[pbc]
        case "LinesSBS" | "LinesSBDO":
            # One open or periodic chain per row and per column.
            groups, layout = [(name,) for name in params], _CHAIN[pbc]
        case "LiftedSBS" | "LiftedSBDO":
            prefix = model.removeprefix("Lifted").lower()
            groups = [(f"{prefix}_horizontal",), (f"{prefix}_vertical",)]
            layout = _CHAIN[pbc]
        case "PEPS" | "PEPSExact" | "PEPDO" | "PEPDOExact":
            groups, layout = [()], _PEPS
        case _:
            raise ValueError(f"Unsupported model {model!r}")
    return [((*group, name), legs) for group in groups for name, legs in layout.items()]


def identity_start(
    model: str,
    params: Params,
    *,
    n_sites: int,
    pbc: bool,
    bond_dim: int,
    kraus_dim: int,
    dtype,
) -> dict:
    """Parameters of ``model`` close to the maximally mixed state.

    In a tensor network only the all-zero bond channel is set, to I/sqrt(2)
    between the physical and the Kraus leg; the other entries keep their
    random values. An exact identity would make the gradients explode or
    vanish. The Kraus dimension must equal the local dimension, 2.
    """
    params = flax.core.unfreeze(params)
    if model == "NDM":
        # cosh(i pi/2) = 0 removes every off-diagonal element, while
        # cosh(+-pi/2) leaves the same weight on every diagonal one.
        diagonal = jnp.pi * jnp.eye(n_sites) / 2
        for name in ("Symm", "ASymm"):
            kernel = params["Mixed"][name]["kernel"]
            params["Mixed"][name]["kernel"] = kernel.at[:n_sites, :n_sites].set(
                diagonal
            )
        return params
    if model not in ("MPDO", "SnakeSBDO", "LiftedSBDO", "PEPDO", "PEPDOExact"):
        raise ValueError(f"Unsupported model {model!r}")
    if kraus_dim != 2:
        raise ValueError(f"identity_start needs kraus_dim == 2, got {kraus_dim}")

    bell_pair = (jnp.eye(2) / jnp.sqrt(2)).astype(dtype)
    num_strings = sum(name.startswith("mpdo_list_") for name in params)
    layout = _tensor_layout(model, pbc=pbc, num_strings=num_strings, params=params)
    for path, legs in layout:
        tensor = _get(params, path).at[..., :, *(0,) * legs, :].set(bell_pair)
        _set(params, path, tensor - _reference(tensor.shape, legs, bond_dim, dtype))
    return params


def enlarge(
    model: str,
    old_params: Params,
    new_params: Params,
    *,
    pbc: bool,
    dtype,
    bond_dim: int | None = None,
    bond_dim_old: int | None = None,
    num_strings: int | None = None,
    kraus_dim: int | None = None,
    initial_overlap: float = 0.0,
    use_visible_bias: bool = True,
    use_hidden_bias: bool = True,
    use_ancilla_bias: bool = True,
) -> dict:
    """Embed the trained ``old_params`` into the larger ``new_params``.

    The old tensors fill the leading block of every bond (or hidden unit);
    the new entries get Gaussian noise of standard deviation 1e-3. Hidden
    densities and the Kraus dimension follow from the parameter shapes; the bond
    dimensions fix the reference point the tensors are stored relative to.
    DiagSBS is meant to grow in its number of strings, a new string starting
    as the factor one: noise on a new diagonal bond only enters as a product
    over all sites. BackflowSBS keeps its paths and encoder, which are copied.
    """
    new_params = flax.core.unfreeze(new_params)
    match model:
        case "DiagSBS":
            # Stored relative to one: zero the new bonds of the old strings, and
            # let a new string of ones, 1/D on its first site, contribute one.
            old, new = old_params["tensors"], new_params["tensors"]
            reference = np.zeros(new.shape)
            reference[: len(old)] = 1
            reference[len(old) :, 0] = 1 - 1 / new.shape[-1]
            new_params["tensors"] = _embed(old, new, 1, reference)
            return new_params
        case "BackflowSBS":
            if bond_dim is None or bond_dim_old is None:
                raise ValueError(f"{model} needs bond_dim and bond_dim_old")
            small, large = (
                site_reference(kraus_dim, D, initial_overlap, dtype)
                for D in (bond_dim_old, bond_dim)
            )
            for name, old in old_params.items():
                if name.startswith("tensors_"):
                    new_params[name] = _embed(old, new_params[name], small, large)
                elif name == "projection":
                    new_params[name] = _embed(old, new_params[name], 0, 0)
                else:
                    new_params[name] = old
            return new_params
        case "RBM":
            padded = [("Dense", "kernel")]
            padded += [("Dense", "bias")] if use_hidden_bias else []
            copied = [("visible_bias",)] if use_visible_bias else []
            entries = [(path, 0) for path in padded]
        case "NDM":
            padded = [("Mixed", "ASymm", "kernel"), ("Mixed", "Symm", "kernel")]
            padded += [(name, "Dense", "kernel") for name in _PURE_RBM]
            padded += [("Mixed", "bias")] if use_ancilla_bias else []
            padded += (
                [(n, "Dense", "bias") for n in _PURE_RBM] if use_hidden_bias else []
            )
            copied = (
                [(n, "visible_bias") for n in _PURE_RBM] if use_visible_bias else []
            )
            entries = [(path, 0) for path in padded]
        case _:
            entries = _tensor_layout(
                model, pbc=pbc, num_strings=num_strings, params=new_params
            )
            copied = []
            if bond_dim is None or bond_dim_old is None:
                raise ValueError(f"{model} needs bond_dim and bond_dim_old")

    for path, legs in entries:
        old, new = _get(old_params, path), _get(new_params, path)
        embedded = _embed(
            old,
            new,
            _reference(old.shape, legs, bond_dim_old, dtype),
            _reference(new.shape, legs, bond_dim, dtype),
        )
        _set(new_params, path, embedded)
    for path in copied:
        _set(new_params, path, _get(old_params, path))
    return new_params
