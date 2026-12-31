"""Parameter surgery on trained tensor networks and neural density matrices.

``identity_start`` moves a fresh density operator close to the maximally mixed
state and ``enlarge`` embeds a trained smaller model (bond dimension, number of
diagonal strings or hidden density) into a larger one.

A tensor network stores its tensors minus a fixed reference point, such as an
identity between two bonds. Both functions work on the tensors themselves and
subtract the reference point again.
"""

from collections.abc import Mapping
from typing import Any

import flax
import jax
import jax.numpy as jnp
import netket as nk
from flax import linen as nn

from ._chain import identity_offset
from .backflow import BackflowSBS, site_reference
from .fermionic_pepdo import FermionicPEPDO
from .mps import _Matrices
from .pepdo import AbstractPEPDOOpen
from .peps import AbstractPEPSOpen
from .sbs import DiagSBS, _Strings

type Params = Mapping[str, Any]

_NETWORKS = _Matrices, _Strings, AbstractPEPSOpen, AbstractPEPDOOpen

_LEGS = {
    **dict.fromkeys(("left_tensors", "right_tensors"), 1),
    **dict.fromkeys(("middle_tensors", "tensors"), 2),
    **{f"{c}_corner": 2 for c in ("left_up", "right_up", "left_dn", "right_dn")},
    **{f"{b}_border": 3 for b in ("up", "dn", "left", "right")},
    "grid": 4,
}
"""Number of bond legs of the site tensors of ``_NETWORKS``, by parameter name."""


def _reference(model, name, shape):
    """The reference point of the parameter ``name`` of ``model``."""
    match model:
        case BackflowSBS() if name.startswith("tensors_"):
            return site_reference(
                model.kraus_dim,
                model.bond_dim,
                model.initial_overlap,
                model.param_dtype,
            )
        case BackflowSBS() | FermionicPEPDO() | nk.models.RBM() | nk.models.NDM():
            return 0
    if not isinstance(model, _NETWORKS):
        raise ValueError(f"No parameter surgery is known for {type(model).__name__}.")
    legs = _LEGS[name]
    if legs == 1:
        return 1
    # In the bulk of a PEPS the identity joins two pairs of bonds: (north, west) and
    # (south, east).
    return identity_offset(shape, model.bond_dim ** (legs // 2), model.param_dtype)


def _embed(old, new):
    """``old`` in the leading block of ``new``, whose other entries are divided by ten."""
    return (new / 10).at[tuple(map(slice, old.shape))].set(old)


def identity_start(model: nn.Module, params: Params) -> dict:
    """Parameters of the density operator ``model`` close to the maximally mixed state.

    In a tensor network only the entries whose bond indices are all zero are set, to
    I/sqrt(d) between the physical and the Kraus leg; the other entries keep the
    random values of ``params``. An exact identity would make the gradients explode
    or vanish. The Kraus dimension must equal the local dimension d.
    """
    params = flax.core.unfreeze(params)
    if isinstance(model, nk.models.NDM):
        # cosh(i pi/2) = 0 removes every off-diagonal element, while
        # cosh(+-pi/2) leaves the same weight on every diagonal one.
        for dense in (params["Mixed"][name] for name in ("Symm", "ASymm")):
            n = len(dense["kernel"])
            diagonal = jnp.pi * jnp.eye(n) / 2
            dense["kernel"] = dense["kernel"].at[:n, :n].set(diagonal)
        return params

    d = getattr(model, "kraus_dim", None)
    if not isinstance(model, _NETWORKS) or d != model.hilbert.local_size:
        raise ValueError(
            f"No identity start is known for {type(model).__name__} with kraus_dim={d}."
        )

    def start(path, stored):
        name = path[-1].key
        bell_pair = (jnp.eye(d) / jnp.sqrt(d)).astype(stored.dtype)
        tensor = stored.at[..., :, *(0,) * _LEGS[name], :].set(bell_pair)
        return tensor - _reference(model, name, stored.shape)

    return jax.tree_util.tree_map_with_path(start, params)


def enlarge(
    small: nn.Module, small_params: Params, large: nn.Module, large_params: Params
) -> dict:
    """Parameters of ``large`` that keep the trained state of ``small``.

    The tensors of ``small`` fill the leading block of every bond (or hidden unit).
    The new entries are a tenth of their fresh random values in ``large_params``: if
    they were zero, so would be their gradients. Parameters that only ``large`` has,
    such as those of a new encoder, stay fresh.

    A ``DiagSBS`` is meant to grow in its number of strings, a new string starting
    as the factor one: noise on a new diagonal bond only enters as a product over
    all sites.
    """
    small_params, large_params = map(flax.core.unfreeze, (small_params, large_params))
    if isinstance(large, DiagSBS):
        old, new = small_params["tensors"], large_params["tensors"]
        # Stored relative to one. A string of ones, with 1/D on the first site, is the
        # factor one: each of the D values of its bond index contributes 1/D.
        factor = jnp.ones_like(new).at[:, 0].set(1 / large.bond_dim)
        factor = factor.at[: len(old)].set(0)
        return {"tensors": _embed(old + 1, new) + factor - 1}

    def embed(path, old, new):
        name = path[-1].key
        if path[0].key == "encoder" and old.shape != new.shape:
            raise ValueError("The encoder of a BackflowSBS cannot grow.")
        tensor = _embed(old + _reference(small, name, old.shape), new)
        return tensor - _reference(large, name, new.shape)

    shared = {name: large_params[name] for name in small_params}
    return large_params | jax.tree_util.tree_map_with_path(embed, small_params, shared)
