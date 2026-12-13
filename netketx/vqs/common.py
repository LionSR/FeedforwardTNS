"""Share NetKet's operator dispatch registry, including its Hilbert checks."""

from netket.vqs.mc import (
    check_hilbert as check_hilbert,
    get_local_kernel as get_local_kernel,
    get_local_kernel_arguments as get_local_kernel_arguments,
)
