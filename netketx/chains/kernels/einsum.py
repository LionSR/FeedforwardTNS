"""The contractions written with ``einsum``: any backend, bond dimension and dtype.

A partial product, or environment, has axes (chains, samples, rows, D). The left one of position ``p`` is
the product of the sites before ``p``, the right one, stored transposed, that of the sites from ``p`` on.
Environments are rescaled at every step. All results are ratios with the same environments above and
below, so the factors cancel.

Every step is a product with a whole site tensor, which all samples share, and picks the state afterwards.
This is one matrix product per chain. The matrices that the samples select would be ``d`` times less work,
but writing one matrix per sample to memory takes longer. The products ask for full precision: the default of
a GPU for single precision can be TF32, which changes one Metropolis decision in a few thousand.
"""

from functools import partial
from itertools import groupby

import jax
import jax.numpy as jnp
import numpy as np
from netket.jax import dtype_complex


def available(D, dtype, closed):
    return True


def _forward(environment, sites):
    """Append a site (chains, d, D, D) in every state: (chains, samples, rows, d, D)."""
    return jnp.einsum("cnra,csab->cnrsb", environment, sites, precision="highest")


def _backward(environment, sites):
    """Put a site (chains, d, D, D) in front, in every state: (chains, samples, rows, d, D)."""
    return jnp.einsum("cnrb,csab->cnrsa", environment, sites, precision="highest")


@partial(jax.custom_jvp, nondiff_argnums=(2,))
def pick(array, states, axis=3):
    """The part of (chains, samples, ...) with the states (chains, samples) on ``axis``.

    The default is that of ``_forward`` and ``_backward``. The derivative is the one of a product with a
    one-hot vector, because the transpose of indexing is slow on a GPU. See ``netketx.models._chain.pick``.
    """
    index = jnp.expand_dims(states, tuple(range(2, array.ndim)))
    return jnp.take_along_axis(array, index, axis=axis).squeeze(axis)


@pick.defjvp
def _pick_jvp(axis, primals, tangents):
    array, states = primals
    selected = jax.nn.one_hot(states, array.shape[axis], dtype=array.dtype)
    others = [k for k in range(2, array.ndim) if k != axis]
    selected = jnp.expand_dims(selected, others)
    return pick(array, states, axis), jnp.sum(tangents[0] * selected, axis=axis)


def _forward_all(environment, sites, states):
    return _forward(environment, sites)


def _backward_all(environment, sites, states):
    return _backward(environment, sites)


def _rescale(environment):
    scale = jnp.max(jnp.abs(environment), axis=(-2, -1), keepdims=True)
    # Every result is independent of the scale, and so is its derivative.
    scale = jax.lax.stop_gradient(jnp.where(scale > 0, scale, 1))
    return environment / scale, scale


def log_amplitude(chains, states):
    return fold(chains, states, chains.ends(len(states)), _forward_all)


def fold(chains, states, end, forward):
    """The logarithm of the product of all chains.

    ``end`` is the empty product, and ``forward(environment, site, state)`` appends a site in every state.
    """
    labels, sites = chains.labels(states), chains.tensors.swapaxes(0, 1)

    def visit(carry, column):
        environment, lognorm = carry
        site, state = column
        environment, scale = _rescale(pick(forward(environment, site, state), state))
        return (environment, lognorm + jnp.log(scale[..., 0, 0])), None

    start = end, jnp.zeros_like(end.real, shape=end.shape[:2])
    (environment, lognorm), _ = jax.lax.scan(visit, start, (sites, labels))
    value = jnp.sum(environment * end, axis=(-2, -1))
    logs = jnp.log(value.astype(dtype_complex(value.dtype))) + lognorm
    return jnp.sum(logs, axis=0)


def tables(chains, labels, *, pairs=(), factors=False):
    r"""Ratios of every chain with one or two sites replaced, and its derivatives.

    Args:
        labels: (length, chains, samples), from ``Chains.labels``.
        pairs: triples (chain, p, q) with ``p < q``, sorted by the distance ``q - p``.
        factors: also return the derivatives.

    Returns:
        single: (length, chains, samples, d), the ratio for every state of every position.
        joint: (len(pairs), samples, d, d), the ratio for all states of ``p`` and ``q``.
        factors: ``left`` and ``right`` (length, chains, samples, rows, D) with
            :math:`\partial \ln\psi / \partial A_{ab} = \sum_r \mathrm{left}_{ra} \mathrm{right}_{rb}`
            for the tensor of the selected state, or ``None``.
    """
    end = chains.ends(labels.shape[-1])
    return replacements(
        chains.tensors, labels, end, _forward_all, _backward_all, pairs, factors
    )


def replacements(tensors, labels, end, forward, backward, pairs, factors=False):
    """``tables`` for any environments.

    ``end`` is the empty product (chains, samples, rows, D). ``forward(environment, site, state)`` and
    ``backward`` append a site in every state to an environment, (chains, samples, rows, d, D). The ratio
    is the sum of the products of the entries of the left and the right environment.
    """
    sites = tensors.swapaxes(0, 1)

    def to_left(right, column):
        site, state = column
        opened = backward(right, site, state)
        return _rescale(pick(opened, state))[0], (opened, right if factors else None)

    _, (partners, rights) = jax.lax.scan(to_left, end, (sites, labels), reverse=True)

    def to_right(left, column):
        site, state, partner = column
        opened = forward(left, site, state)
        amplitudes = jnp.einsum("cnra,cnrsa->cns", left, partner, precision="highest")
        value = pick(amplitudes, state, 2)[..., None]
        gradient = left / value[..., None] if factors else None
        new = _rescale(pick(opened, state))[0]
        return new, (amplitudes / value, opened if pairs else None, gradient)

    _, (single, opened, lefts) = jax.lax.scan(to_right, end, (sites, labels, partners))
    joint = None
    if pairs:
        joint = _joint(sites, labels, opened, partners, pairs, forward)
    return single, joint, (lefts, rights) if factors else None


def _joint(sites, labels, opened, partners, pairs, forward):
    """Carry the chains that are open at ``p`` to every ``q``, for all pairs at the same time."""
    chain, first, last = np.array(pairs).T
    out, distance = [], 1
    # One row per open position. The rows that have no pair at a larger distance are dropped.
    rows = sorted({(p, c) for c, p, _ in pairs})
    p, c = np.array(rows).T
    # The state of the open position becomes a part of the rows.
    n, bond = opened.shape[2], opened.shape[-1]
    carried = opened[p, c].reshape(len(rows), n, -1, bond)
    for gap, group in groupby(range(len(pairs)), lambda k: last[k] - first[k]):
        group = np.fromiter(group, int)
        remaining = {(first[k], chain[k]) for k in range(group[0], len(pairs))}
        keep = np.array([k for k, row in enumerate(rows) if row in remaining])
        rows = [rows[k] for k in keep]
        carried, (p, c) = carried[keep], np.array(rows).T
        for step in range(distance, gap):
            state = labels[p + step, c]
            moved = forward(carried, sites[p + step, c], state)
            carried = _rescale(pick(moved, state))[0]
        distance = gap
        place = np.array([rows.index((first[k], chain[k])) for k in group])
        c, p, q = chain[group], first[group], last[group]
        partner = partners[q, c]
        left = carried[place].reshape(len(group), n, *partner.shape[2:])
        amplitudes = jnp.einsum("knrsb,knrtb->knst", left, partner, precision="highest")
        value = pick(pick(amplitudes, labels[p, c], 2), labels[q, c], 2)
        out.append(amplitudes / value[..., None, None])
    return jnp.concatenate(out)


def propose(states, i, j, proposal, sizes):
    """Symmetric proposals for the states (samples, sites) at two sites, or at one if they are equal.

    A state ``u * sizes[1] + v`` has two labels, the row and the column state of a density matrix;
    ``sizes[1]`` is 1 otherwise. A pair exchanges both labels (0), the first (1) or the second (2),
    as told by ``proposal``. At a single site ``proposal`` is added to the state.
    """
    n = jnp.arange(len(states))
    a, b = states[n, i], states[n, j]
    second = sizes[1]
    (u, v), (x, y) = jnp.divmod(a, second), jnp.divmod(b, second)
    swap_u, swap_v = proposal != 2, proposal != 1
    new = jnp.where(swap_u, x, u) * second + jnp.where(swap_v, y, v)
    partner = jnp.where(swap_u, u, x) * second + jnp.where(swap_v, v, y)
    redrawn = (a + proposal) % (sizes[0] * second)
    single = i == j
    return jnp.where(single, redrawn, new), jnp.where(single, redrawn, partner)


def sweep(chains, plan, states, uniforms, proposals, sizes):
    """Metropolis moves in the order of a ``Schedule``.

    Args:
        states: (samples, sites).
        uniforms: (moves, samples). A move is accepted if the ratio of the absolute values of the
            amplitudes is larger.
        proposals: (moves, samples), see ``propose``.
        sizes: sizes of the two labels of a state.

    Returns:
        The states and the number of accepted moves (samples,).
    """
    tensors, paths = chains.tensors, jnp.array(chains.paths)
    length = tensors.shape[1]
    samples = len(states)
    everyone = jnp.arange(samples)
    end = chains.ends(samples)

    def local_states(states, chain, position):
        """(slots, samples)."""
        return states[:, paths[chain, position]].T

    def to_left(right, column):
        site, state = column
        right = _rescale(pick(_backward(right, site), state))[0]
        return right, right

    columns = tensors.swapaxes(0, 1), chains.labels(states)
    _, rights = jax.lax.scan(to_left, end, columns, reverse=True)
    # Position p holds the left product up to the place of the last move, and the right one behind it.
    environments = jnp.concatenate([end[None], rights[1:], end[None]])

    def renew(environments, states, chain, start, count, most, direction):
        """``count`` steps from ``start``; ``most`` is the largest count of all moves."""
        extend = _forward if direction == 1 else _backward

        def step(k, carry):
            environments, environment = carry
            active = k < count
            # The site between two cuts has the index of the left one.
            cut = start + direction * k
            position = jnp.where(active, cut - (direction == -1), 0)
            state = local_states(states, chain, position)
            new = pick(extend(environment, tensors[chain, position]), state)
            new = jnp.where(active[:, None, None, None], _rescale(new)[0], environment)
            target = jnp.where(active, cut + direction, length + 1)
            environments = environments.at[target, chain].set(new, mode="drop")
            return environments, new

        carry = environments, environments[start, chain]
        if most == 1:
            return step(0, carry)
        return jax.lax.fori_loop(0, jnp.max(count), step, carry) if most else carry

    used = plan.chain >= 0
    most_left = int(np.max((plan.first - plan.left) * used))
    most_right = int(np.max((plan.right - plan.last - 1) * used))
    most_between = int(np.max((plan.last - plan.first - 1) * used))
    any_pair = bool(np.any(plan.last > plan.first))

    def move(carry, inputs):
        environments, states, accepted = carry
        (i, j), slots, uniform, proposal = inputs
        chain, first, last, which, valid_left, valid_right = slots
        used, chain = chain >= 0, jnp.maximum(chain, 0)
        environments, left = renew(
            environments, states, chain, valid_left, first - valid_left, most_left, 1
        )
        environments, right = renew(
            environments, states, chain, valid_right, valid_right - last - 1, most_right, -1
        )  # fmt: skip
        new_i, new_j = propose(states, i, j, proposal, sizes)
        new = jnp.stack([new_i, new_j])
        old = jnp.stack([states[everyone, i], states[everyone, j]])

        # The two branches: the old states and the new ones.
        opened = _forward(left, tensors[chain, first])
        branches = jnp.stack([pick(opened, now[which]) for now in (old, new)], 2)
        branches = branches.reshape(len(chain), samples, -1, *left.shape[2:])
        if any_pair:
            joined = last > first

            def between(k, branches):
                active = k < last - first
                position = jnp.where(active, first + k, 0)
                site, state = (
                    tensors[chain, position],
                    local_states(states, chain, position),
                )
                moved = jnp.einsum(
                    "cnkra,csab->cnkrsb", branches, site, precision="highest"
                )
                moved = pick(moved, state, 4)
                scale = jnp.max(jnp.abs(moved), axis=(2, 3, 4), keepdims=True)
                return jnp.where(
                    active[:, None, None, None, None], moved / scale, branches
                )

            if most_between:
                branches = jax.lax.fori_loop(
                    1, jnp.max(last - first), between, branches
                )
            closing = _backward(right, tensors[chain, last])
            partners = jnp.stack(
                [pick(closing, now[1 - which]) for now in (old, new)], 2
            )
            behind = jnp.where(
                joined[:, None, None, None, None], partners, right[:, :, None]
            )
        else:
            behind = right[:, :, None]
        amplitudes = jnp.sum(branches * behind, axis=(-2, -1))
        ratio = jnp.abs(amplitudes[..., 1] / amplitudes[..., 0])
        ratio = jnp.prod(jnp.where(used[:, None], ratio, 1), axis=0)
        differs = (new[0] != old[0]) | (new[1] != old[1])
        accept = differs & (uniform < ratio)
        states = states.at[:, i].set(jnp.where(accept, new_i, old[0]))
        states = states.at[:, j].set(jnp.where(accept, new_j, states[:, j]))
        return (environments, states, accepted + accept), None

    slots = plan.chain, plan.first, plan.last, plan.which, plan.left, plan.right
    inputs = plan.moves.T, slots, uniforms, proposals
    inputs = (
        tuple(map(jnp.asarray, inputs[0])),
        tuple(map(jnp.asarray, slots)),
        *inputs[2:],
    )
    start = environments, states, jnp.zeros_like(states, jnp.int32, samples)
    (_, states, accepted), _ = jax.lax.scan(move, start, inputs)
    return states, accepted


def overlaps(left, right, states):
    r"""The sum over the sites of the products of derivatives that share the state of the site.

    Args:
        left, right: (sites, samples, D), the factors of open chains.
        states: (sites, samples).

    Returns:
        (samples, samples) in double precision:
        :math:`\sum_x \delta_{s_x s'_x} (l_x \cdot \bar l'_x) (r_x \cdot \bar r'_x)`.
    """
    samples = states.shape[-1]
    double = jnp.result_type(left.dtype, jnp.float64)

    def add(total, site):
        l, r, state = site
        product = _gram(l) * _gram(r)
        return total + jnp.where(state[:, None] == state, product, 0), None

    start = jnp.zeros((samples, samples), double)
    return jax.lax.scan(add, start, (left, right, states))[0]


def _gram(a):
    # The default precision of a GPU can be TF32, which is not enough for a Gram matrix.
    return jnp.matmul(a, a.conj().T, precision="highest")
