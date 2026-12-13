"""Geometry of string-bond paths (arXiv:0908.4036, Fig. 1) and snakes."""

from collections.abc import Sequence
from itertools import chain, combinations, permutations, product
from math import gcd, lcm, prod
from operator import index


def strings(
    shape: Sequence[int], pattern: str = "lines", *, pbc: bool = False
) -> tuple[tuple[int, ...], ...]:
    """Return one family of paths on a rectangle or cuboid, last axis fastest.

    Shape contains two or three positive sizes. Sites are numbered from zero.
    Paths never repeat the first site to indicate closure. With periodic
    boundaries, lines and diagonals are cycles; loops are always cycles.

    * lines: axis-parallel fibers, fastest axis first (rows before columns).
    * loops: one four-site perimeter per elementary plaquette, including
      seam-crossing plaquettes if periodic.
    * diagonals: both slopes in each coordinate plane, maximal open paths
      of length >= 2 or complete winding cycles on a torus.
    * snakes: one open nearest-neighbor sweep per permutation of the axes
      (lexicographic, outermost to innermost), independent of pbc.

    Planes use increasing axis pairs and then row-major slice origins.
    Singleton axes give singleton lines but do not span plaquettes or
    diagonals. Distinct anchors, slopes or axis orders are retained even
    when they give equivalent paths on small lattices.
    """
    if not isinstance(shape, Sequence) or len(shape) not in (2, 3):
        raise ValueError("shape must be a sequence of two or three sizes")
    if any(isinstance(n, bool) for n in shape):
        raise TypeError("shape sizes must be integers, not booleans")
    shape = tuple(index(n) for n in shape)
    if min(shape) < 1:
        raise ValueError("shape sizes must be positive")
    if not isinstance(pbc, bool):
        raise TypeError("pbc must be a boolean")

    strides = tuple(prod(shape[i + 1 :]) for i in range(len(shape)))
    if pattern == "lines":
        return tuple(_lines(shape, strides))
    if pattern == "loops":
        return tuple(_loops(shape, strides, pbc))
    if pattern == "diagonals":
        return tuple(_diagonals(shape, strides, pbc))
    if pattern == "snakes":
        orders = permutations(range(len(shape)))
        return tuple(_snake(shape, strides, axes) for axes in orders)
    raise ValueError(f"unknown string pattern: {pattern!r}")


def _origins(shape, strides, axes):
    """Flat offsets of slices with the specified axes free to vary."""
    offsets = [
        range(0, n * stride, stride)
        for i, (n, stride) in enumerate(zip(shape, strides))
        if i not in axes
    ]
    return map(sum, product(*offsets))


def _lines(shape, strides):
    for i in reversed(range(len(shape))):
        step = strides[i]
        for base in _origins(shape, strides, (i,)):
            yield tuple(range(base, base + shape[i] * step, step))


def _planes(shape, strides):
    for i, j in combinations(range(len(shape)), 2):
        if shape[i] > 1 and shape[j] > 1:
            for base in _origins(shape, strides, (i, j)):
                yield base, shape[i], shape[j], strides[i], strides[j]


def _loops(shape, strides, pbc):
    for base, h, w, down, right in _planes(shape, strides):
        for r in range(h if pbc else h - 1):
            top = base + r * down
            bottom = base + (r + 1) % h * down
            for c in range(w if pbc else w - 1):
                left = c * right
                end = (c + 1) % w * right
                yield top + left, top + end, bottom + end, bottom + left


def _diagonals(shape, strides, pbc):
    for base, h, w, down, right in _planes(shape, strides):
        for sign in (1, -1):
            if pbc:
                # c - sign*r modulo gcd(h, w) labels the winding orbits.
                for start in range(gcd(h, w)):
                    yield tuple(
                        base + (k % h) * down + ((start + sign * k) % w) * right
                        for k in range(lcm(h, w))
                    )
            else:
                # Each maximal diagonal starts on the top or the incoming side.
                side = 0 if sign == 1 else w - 1
                top = ((0, c) for c in range(w))
                edge = ((r, side) for r in range(1, h))
                for r, c in chain(top, edge):
                    length = min(h - r, w - c if sign == 1 else c + 1)
                    if length > 1:
                        start = base + r * down + c * right
                        step = down + sign * right
                        yield tuple(range(start, start + length * step, step))


def _snake(shape, strides, axes):
    path = (0,)
    for axis in reversed(axes):
        # Reflect the entire previous sweep so consecutive slices meet.
        path = tuple(
            i * strides[axis] + site
            for i in range(shape[axis])
            for site in (reversed(path) if i % 2 else path)
        )
    return path
