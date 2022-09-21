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

from typing import Union, Any

import numpy as np

import jax
from jax import numpy as jnp
from flax import linen as nn
from jax.nn.initializers import zeros, normal

from netket.utils import HashableArray
from netket.utils.types import NNInitFunc
from netket.utils.group import PermutationGroup

from netket import jax as nkjax
from netket import nn as nknn

default_kernel_init = normal(stddev=0.001)


class PureRBMSymm(nn.Module):
    """
    Encodes the pure state |ψ><ψ|, because it acts on row and column
    indices with the same RBM.
    """
    symmetries: Union[HashableArray, PermutationGroup]
    """A group of symmetry operations (or array of permutation indices) over which the layer should be invariant. 
    Numpy/Jax arrays must be wrapped into an :class:`netket.utils.HashableArray`.
    """
    param_dtype: Any = np.float64
    """The param_dtype of the weights."""
    activation: Any = nknn.log_cosh
    """The nonlinear activation function."""
    alpha: Union[float, int] = 1
    """feature density. Number of features equal to alpha * input.shape[-1]"""
    use_hidden_bias: bool = True
    """if True uses a bias in the dense layer (hidden layer bias)."""
    use_visible_bias: bool = True
    """if True adds a bias to the input not passed through the nonlinear layer."""
    precision: Any = None
    """Numerical precision of the computation see `jax.lax.Precision` for details."""

    kernel_init: NNInitFunc =  normal(stddev=0.1)
    """Initializer for the Dense layer matrix."""
    hidden_bias_init: NNInitFunc = normal(stddev=0.1)
    """Initializer for the hidden bias."""
    visible_bias_init: NNInitFunc = normal(stddev=0.1)
    """Initializer for the visible bias."""
    
    def setup(self):
        self.n_symm, self.n_sites = np.asarray(self.symmetries).shape
        self.features = int(self.alpha * self.n_sites / self.n_symm)
        if self.alpha > 0 and self.features == 0:
            raise ValueError(
                f"RBMSymm: alpha={self.alpha} is too small "
                f"for {self.n_symm} permutations, alpha ≥ {self.n_symm / self.n_sites} is needed."
            )
        # print(self.n_symm, self.n_sites, self.features)

    @nn.compact
    def __call__(self, σr_in, σc_in, symmetric=True):
        σr = σr_in
        if σr.ndim < 3:
            σr = jnp.expand_dims(σr, -2)
        σc = σc_in
        if σc.ndim < 3:
            σc = jnp.expand_dims(σc, -2)
        
        
        W = nknn.DenseSymm(
            name="Dense",
            mode="matrix",
            symmetries=self.symmetries,
            features=self.features,
            param_dtype=self.param_dtype,
            use_bias=self.use_hidden_bias,
            kernel_init=self.kernel_init,
            bias_init=self.hidden_bias_init,
            precision=self.precision,
        )
        # print("W.shape=",W.shape)
        xr = self.activation(W(σr))
        xc = self.activation(W(σc))
        # print("xr.shape=",xr.shape)
        xr = xr.reshape(-1, self.features * self.n_symm)
        xr = xr.sum(axis=-1)
        xc = xc.reshape(-1, self.features * self.n_symm)
        xc = xc.sum(axis=-1)
        # print("xr.shape=",xr.shape)
        
        if symmetric:
            y = xr + xc
        else:
            y = xr - xc
            
        # print("y_shape",y.shape)
        
        if self.use_visible_bias:
            v_bias = self.param(
                "visible_bias", self.visible_bias_init, (1,), self.param_dtype
            )
            if symmetric:
                out_bias = v_bias[0] * jnp.sum(σr_in + σc_in, axis=-1)
            else:
                out_bias = v_bias[0] * jnp.sum(σr_in - σc_in, axis=-1)
            # print("out_bias_shape", out_bias.shape)
            y = y + out_bias
            
        # print("y_shape",y.shape)
        return 0.5 * y
        # return 0.5 * y.sum(axis=-1)


class MixedRBMSymm(nn.Module):
    """
    Encodes the pure state |ψ><ψ|, because it acts on row and column
    indices with the same RBM.
    """
    
    symmetries: Union[HashableArray, PermutationGroup]
    """A group of symmetry operations (or array of permutation indices) over which the layer should be invariant. 
    Numpy/Jax arrays must be wrapped into an :class:`netket.utils.HashableArray`.
    """
    param_dtype: Any = np.float64
    """The param_dtype of the weights."""
    activation: Any = nknn.log_cosh
    """The nonlinear activation function."""
    alpha: Union[float, int] = 1
    """feature density. Number of features equal to alpha * input.shape[-1]"""
    use_bias: bool = True
    """if True uses a bias in the dense layer (hidden layer bias)."""
    precision: Any = None
    """numerical precision of the computation see `jax.lax.Precision`for details."""

    kernel_init: NNInitFunc = default_kernel_init
    """Initializer for the Dense layer matrix."""
    bias_init: NNInitFunc = zeros
    """Initializer for the hidden bias."""
    
    def setup(self):
        self.n_symm, self.n_sites = np.asarray(self.symmetries).shape
        self.features = int(self.alpha * self.n_sites / self.n_symm)
        if self.alpha > 0 and self.features == 0:
            raise ValueError(
                f"RBMSymm: alpha={self.alpha} is too small "
                f"for {self.n_symm} permutations, alpha ≥ {self.n_symm / self.n_sites} is needed."
            )

    @nn.compact
    def __call__(self, σr_in, σc_in):
        U_S = nknn.DenseSymm(
            name="Symm",
            mode="matrix",
            symmetries=self.symmetries,
            features=self.features,
            param_dtype=self.param_dtype,
            use_bias=False,
            kernel_init=self.kernel_init,
            precision=self.precision,
        )
        U_A = nknn.DenseSymm(
            name="ASymm",
            mode="matrix",
            symmetries=self.symmetries,
            features=self.features,
            param_dtype=self.param_dtype,
            use_bias=False,
            kernel_init=self.kernel_init,
            precision=self.precision,
        )
        
        σr = σr_in
        if σr.ndim < 3:
            σr = jnp.expand_dims(σr, -2)
        σc = σc_in
        if σc.ndim < 3:
            σc = jnp.expand_dims(σc, -2)
        
        y = U_S(0.5 * (σr + σc)) + 1j * U_A(0.5 * (σr - σc))
        y = y.reshape(-1, self.n_symm, self.features)
        
        
        if self.use_bias:
            bias = self.param(
                "bias",
                self.bias_init,
                # (int(self.alpha),),
                (int(self.features),),
                nkjax.dtype_real(self.param_dtype),
            )
            # print("bias.shape",bias.shape)
            # y = y + bias.reshape(-1,int(self.alpha))
            y = y + bias
        
        # print("y_shape1",y.shape)
        y = self.activation(y)
        # print("y_shape2",y.shape)
        # y = y.reshape(-1, self.features * self.n_symm)
        # print("y_shape3",y.shape)
        # print("y_shape4",y.sum(axis=-1).shape)
        return y.sum(axis=(-1,-2))


class NDMSym(nn.Module):
    """
    Encodes a Positive-Definite Neural Density Matrix using the ansatz from Torlai and
    Melko, PRL 120, 240503 (2018).
    Assumes real param_dtype.
    A discussion on the effect of the feature density for the pure and mixed part is
    given in Vicentini et Al, PRL 122, 250503 (2019).
    """
    
    symmetries: Union[HashableArray, PermutationGroup]
    """A group of symmetry operations (or array of permutation indices) over which the layer should be invariant. 
    Numpy/Jax arrays must be wrapped into an :class:`netket.utils.HashableArray`.
    """
    param_dtype: Any = np.float64
    """The param_dtype of the weights."""
    activation: Any = nknn.log_cosh
    """The nonlinear activation function."""
    alpha: Union[float, int] = 1
    """The feature density for the pure-part of the ansatz.
    Number of features equal to alpha * input.shape[-1]
    """
    beta: Union[float, int] = 1
    """The feature density for the mixed-part of the ansatz.
    Number of features equal to beta * input.shape[-1]
    """
    use_hidden_bias: bool = True
    """if True uses a bias in the dense layer (hidden layer bias)."""
    use_ancilla_bias: bool = True
    """if True uses a bias in the dense layer (hidden layer bias)."""
    use_visible_bias: bool = True
    """if True adds a bias to the input not passed through the nonlinear layer."""
    precision: Any = None
    """numerical precision of the computation see `jax.lax.Precision`for details."""

    kernel_init: NNInitFunc = default_kernel_init
    """Initializer for the Dense layer matrix."""
    bias_init: NNInitFunc = default_kernel_init
    """Initializer for the hidden bias."""
    visible_bias_init: NNInitFunc = default_kernel_init
    """Initializer for the visible bias."""
    
    # def setup(self):
    #     self.n_symm, self.n_sites = np.asarray(self.symmetries).shape
    #     self.features = int(self.alpha * self.n_sites / self.n_symm)
    #     if self.alpha > 0 and self.features == 0:
    #         raise ValueError(
    #             f"RBMSymm: alpha={self.alpha} is too small "
    #             f"for {self.n_symm} permutations, alpha ≥ {self.n_symm / self.n_sites} is needed."
    #         )

    @nn.compact
    def __call__(self, σ):
        σr, σc = jax.numpy.split(σ, 2, axis=-1)

        ψ_S = PureRBMSymm(
            symmetries=self.symmetries,
            name="PureSymm",
            alpha=self.alpha,
            activation=self.activation,
            param_dtype=self.param_dtype,
            use_hidden_bias=self.use_hidden_bias,
            use_visible_bias=self.use_visible_bias,
            visible_bias_init=self.visible_bias_init,
            kernel_init=self.kernel_init,
            hidden_bias_init=self.bias_init,
            precision=self.precision,
        )

        ψ_A = PureRBMSymm(
            symmetries=self.symmetries,
            name="PureASymm",
            alpha=self.alpha,
            activation=self.activation,
            param_dtype=self.param_dtype,
            use_hidden_bias=self.use_hidden_bias,
            use_visible_bias=self.use_visible_bias,
            visible_bias_init=self.visible_bias_init,
            kernel_init=self.kernel_init,
            hidden_bias_init=self.bias_init,
            precision=self.precision,
        )

        Π = MixedRBMSymm(
            symmetries=self.symmetries,
            name="Mixed",
            alpha=self.beta,
            param_dtype=self.param_dtype,
            use_bias=self.use_ancilla_bias,
            activation=self.activation,
            kernel_init=self.kernel_init,
            bias_init=self.bias_init,
            precision=self.precision,
        )
        # print("ψ_S",ψ_S(σr, σc, symmetric=True).shape)
        # print("ψ_A",ψ_A(σr, σc, symmetric=False).shape)
        # print("Π",Π(σr, σc).shape)
        return (
            ψ_S(σr, σc, symmetric=True) + 1j * ψ_A(σr, σc, symmetric=False) + Π(σr, σc)
        )
