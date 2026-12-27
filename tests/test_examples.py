"""The examples run with the present library and respect the variational principle."""

import pytest

from examples.spin_sbs import study


# The bounds lie below the excess after one update: 0.03 without and 0.36 with beta.
@pytest.mark.parametrize(("beta", "bound"), [(None, 0.02), (0.4, 0.32)])
def test_backflow_study(beta, bound, tmp_path):
    rows = study(
        beta,
        models=[dict(encoder="graph", bond_dim=2)],
        seeds=(1,),
        steps=20,
        samples=64,
        validation=256,
        root=tmp_path,
    )
    assert -0.05 < rows["excess"].item() < bound
