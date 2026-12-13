"""Stochastic smoke tests only: no enumeration or diagonalization."""

import jax
import jax.numpy as jnp
import netket as nk
import numpy as np
import pytest

import netketx as nkx
from netketx.operator.ham_chiral_spin_liquid import plaquette_triangles


@pytest.mark.parametrize("L", [2, 3, 4, 6, 10])
def test_plaquettes(L):
    seen = set()
    for t in plaquette_triangles(L):
        assert min(t) >= 0 and max(t) < L**2
        assert frozenset(t) not in seen
        seen.add(frozenset(t))
        (x, y), (a, b), (c, d) = [divmod(i, L) for i in t]
        assert max(x, a, c) - min(x, a, c) == max(y, b, d) - min(y, b, d) == 1
        assert (a - x) * (d - y) - (b - y) * (c - x) == 1
    assert len(seen) == 4 * (L - 1) ** 2


@pytest.mark.parametrize("kind", ["ising", "csl", "hubbard"])
def test_replica_moves(kind):
    g = nk.graph.Square(4, pbc=False)
    if kind == "hubbard":
        hi = nk.hilbert.SpinOrbitalFermions(
            g.n_nodes, s=0.5, n_fermions_per_spin=(7, 6)
        )
    else:
        hi = nk.hilbert.Spin(0.5, N=g.n_nodes, total_sz=0 if kind == "csl" else None)
    q, p = nkx.sampler.renyi_samplers(hi, g, n_chains=256)
    assert (q.machine_pow, p.machine_pow) == (2, 1)
    z = q.rule.random_state(q, None, None, None, jax.random.key(42))
    np.testing.assert_array_equal(*np.split(z, 2, axis=1))

    def propose(s):
        return q.rule.transition(q, None, None, None, jax.random.key(7), s)[0]

    zp = jax.jit(propose)(z)
    # Replaying the same random permutation must undo it, including on unequal copies.
    np.testing.assert_array_equal(propose(zp), z)
    changed = np.any(np.asarray(zp != z).reshape(256, 2, hi.size), axis=2)
    assert np.any(changed.all(1)) and np.any(changed.sum(1) == 1)
    if kind == "hubbard":
        sums = np.asarray(zp).reshape(-1, 2, g.n_nodes).sum(-1)
        assert np.all(sums == (7, 6))
    if kind == "csl":
        assert np.all(np.asarray(zp).reshape(-1, hi.size).sum(-1) == 0)


def test_ising_mixed_chains():
    g = nk.graph.Square(4, pbc=False)
    hi = nk.hilbert.Spin(0.5, N=g.n_nodes)
    q, p = nkx.sampler.renyi_samplers(hi, g, n_chains=8)
    model = nkx.models.SnakeSBDO(
        hi, bond_dim=2, num_strings=1, log_mode=True, param_dtype=jnp.complex128
    )
    vs = nk.vqs.MCMixedState(
        q, model, sampler_diag=p, n_samples=32, n_samples_diag=32, seed=3
    )
    assert vs.samples.shape[-1] == 2 * hi.size
    assert vs.diagonal.samples.shape[-1] == hi.size
    assert np.isfinite(vs.log_value(vs.samples.reshape(-1, 2 * hi.size))).all()
    assert np.isfinite(
        vs.diagonal.log_value(vs.diagonal.samples.reshape(-1, hi.size))
    ).all()


@pytest.mark.parametrize("kind", ["ising", "csl"])
def test_ground_state_step(kind):
    if kind == "csl":
        H, hi, g = nkx.operator.chiral_spin_liquid(4)
        sampler = nk.sampler.MetropolisExchange(hi, graph=g, n_chains=8)
    else:
        H, hi = nkx.operator.quantum_ising2D(4, J=-1, h=3)
        sampler = nk.sampler.MetropolisLocal(hi, n_chains=8)
    model = nkx.models.SnakeSBS(
        hi, bond_dim=2, num_strings=1, param_dtype=jnp.complex128
    )
    vs = nk.vqs.MCState(sampler, model, n_samples=32, seed=7)
    driver = nk.driver.VMC(
        H, nk.optimizer.Sgd(learning_rate=1e-5), variational_state=vs
    )
    driver.run(n_iter=1, show_progress=False)
    assert np.isfinite(driver.energy.mean)
    if kind == "csl":
        assert np.isfinite(vs.expect(nkx.operator.obs_chiral(4, hi)).mean)
