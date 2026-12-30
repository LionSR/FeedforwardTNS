"""An open PEPS as the one object that samplers, operators and drivers work with."""

from dataclasses import dataclass, replace
from functools import partial
from types import ModuleType

import jax
import jax.numpy as jnp

from . import energy, kernels
from .boundary import (
    absorb_row,
    closed,
    cut_row,
    log_amplitude,
    log_derivative,
    project_back,
    reflect,
    rotate,
    scan_columns,
    select,
    trivial_boundary,
)


@partial(
    jax.tree_util.register_dataclass,
    data_fields=["tensors"],
    meta_fields=["chi", "kernel"],
)
@dataclass(frozen=True)
class Ket:
    """An open PEPS ready to be contracted. A site is in one of the ``d`` states.

    Args:
        tensors: (L, L, d, D, D, D, D), as from ``AbstractPEPSOpen.site_tensors``.
        chi: bond dimension of the boundary MPS.
        kernel: a module of ``kernels``.
    """

    tensors: jax.Array
    chi: int
    kernel: ModuleType

    @classmethod
    def build(cls, tensors, chi, impl="auto"):
        """``impl`` is ``"auto"`` or a name in ``kernels.IMPLEMENTATIONS``."""
        kernel = kernels.choose(impl, chi, tensors.shape[-1], tensors.dtype)
        return cls(tensors, chi, kernel)

    def truncated(self, chi):
        """The same tensors, contracted with another bond dimension of the boundary."""
        impl = "einsum" if self.kernel is kernels.einsum else "auto"
        return Ket.build(self.tensors, chi, impl)

    def log_amplitude(self, qn):
        """Complex logarithm of the amplitude of the states ``qn`` (L, L)."""
        return log_amplitude(select(self.tensors, qn), self.chi, self.kernel)

    def log_derivative(self, qn):
        """``log_amplitude``, and its derivatives with respect to the tensors of the states ``qn``."""
        return log_derivative(select(self.tensors, qn), self.chi, self.kernel)

    def local_energy(self, qn, terms):
        """See ``energy.local_energy``."""
        return energy.local_energy(self, qn, terms)

    def local_energies(self, states, terms):
        """``local_energy`` of many configurations (samples, L * L)."""
        L = len(self.tensors)
        return jax.vmap(lambda qn: self.local_energy(qn, terms))(
            states.reshape(-1, L, L)
        )

    def local_energy_and_derivative(self, qn, terms):
        """See ``energy.local_energy_and_derivative``."""
        return energy.local_energy_and_derivative(self, qn, terms)

    def rotated(self):
        """The network on the lattice rotated by 90 degrees."""
        return replace(self, tensors=rotate(self.tensors))

    def reflected(self):
        """The network on the lattice reflected about its diagonal."""
        return replace(self, tensors=reflect(self.tensors))

    def boundary(self):
        return trivial_boundary(len(self.tensors), self.tensors.dtype)

    def absorb(self, boundary, y, states, from_below=False):
        """The ``boundary``, None for the first row, with the row ``y`` absorbed.

        Boundaries from below supply the test vectors of ``absorb_above``, so their first row is filled up to
        ``chi``.
        """
        row = self.tensors[y, jnp.arange(len(states)), states]
        row = row.swapaxes(-4, -1) if from_below else row
        return absorb_row(boundary, row, self.chi, self.kernel, from_below)[0]

    def absorb_above(self, boundary, y, states, lefts):
        """``absorb`` from above without random vectors: the lower boundary is the sketch.

        ``lefts`` are the environments (chi, D, chi) left of every column of the row. They are the product of
        the boundary and the row times the ``chi`` states of the lower boundary, which are the directions
        that enter the amplitude, and a sweep has them already.

        Returns:
            The new boundary, and the logarithm of the norm that was divided out.
        """
        row = self.tensors[y, jnp.arange(len(states)), states]
        if boundary is None:
            return absorb_row(None, row, self.chi, self.kernel)
        return project_back(boundary, row, lefts, self.chi, self.kernel)

    def closed(self):
        """The environment beyond the end of a row."""
        return closed(self.tensors.dtype)

    def _site(self, top, y, x, bottom):
        """All states of the site ``x`` of the row ``y``, with the bonds that it has."""
        return cut_row(self.tensors[y], top.shape[-1], bottom.shape[-1])[x]

    # The tensors at the edges have other shapes, so there is no loop over the columns.
    over_columns = staticmethod(scan_columns)

    def open_right(self, left, top, y, x, bottom):
        """``left`` moved across the column ``x``, for all states of its site."""
        return self.kernel.move_right(left, top, self._site(top, y, x, bottom), bottom)

    def open_left(self, right, top, y, x, bottom):
        """``right`` moved across the column ``x``, for all states of its site."""
        return self.kernel.move_left(right, top, self._site(top, y, x, bottom), bottom)
