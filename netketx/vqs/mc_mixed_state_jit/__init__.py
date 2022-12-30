# Copyright 2021 The NetKet Authors - All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#    http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.


from .entropy_grad import entropy_and_grad
from .entropy import entropy_sample, purity_sample
# from .expect_grad import expect_and_grad
# from .expect_grad import expect_and_forces
from .expect_grad import expect_and_grad_operator
from .expect_forces import expect_and_forces_operator

from .finite_energy_grad import finite_energy_and_grad
from .free_energy_grad import free_energy_and_grad

from .state import MCMixedStateThermalJIT

from .kernels import local_values_op_op_cost

# from . import expect
# from . import expect_chunked

from netket.utils import _hide_submodules

_hide_submodules(__name__)
