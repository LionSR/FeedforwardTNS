"""Local operators for any model whose ``network()`` is a product of chains."""

from netketx.chains import pair_terms

from .network import NetworkOperator


class PairOperator(NetworkOperator):
    r"""A sum of terms on single sites and on pairs of sites, near or far, on any lattice.

    A ``NetworkOperator`` with the terms of ``netketx.chains``. These do not depend on the model, so it
    also serves models that ``network_terms`` does not know. An operator with other terms is refused here
    and not at the first evaluation.
    """

    def __init__(self, operator, *, dtype=None, impl="auto"):
        super().__init__(operator, dtype=dtype, impl=impl)
        self._pair_terms = pair_terms(operator)

    def terms(self, model):
        return self._pair_terms
