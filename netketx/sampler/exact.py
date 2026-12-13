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

"""Keep the old raw-amplitude API; delegate sampling to NetKet."""

from netket import sampler as nks
from netket.utils import wrap_afun

from .metropolis import _log_model


class ExactSampler(nks.ExactSampler):
    def log_pdf(self, model):
        return super().log_pdf(_log_model(model))

    def _reset(self, machine, parameters, state):
        return super()._reset(wrap_afun(_log_model(machine)), parameters, state)
