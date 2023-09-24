import jax
from jax import numpy as jnp

from pepdo_abstract import AbstractPEPDOOpen


class PEPDOOpenSVD(AbstractPEPDOOpen):
    Dmax: int = 4

    def contract_pepdo(self, qn_r, qn_c):
        return 0
