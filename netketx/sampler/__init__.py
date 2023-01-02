from . import rules

# Shorthand
# Metropolis = MetropolisSampler
# MetropolisNumpy = MetropolisSamplerNumpy

# Replacements for efficiency
# MetropolisHamiltonian = MetropolisHamiltonianNumpy
# MetropolisCustom = MetropolisCustomNumpy


from netket.utils import _hide_submodules

_hide_submodules(__name__)
