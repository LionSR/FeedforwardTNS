"""Geometry checks for string paths."""

from collections import Counter
from itertools import combinations, pairwise, product
from math import factorial, prod

import pytest

from netketx.models import strings


def test_rectangle():
    assert strings((2, 3)) == ((0, 1, 2), (3, 4, 5), (0, 3), (1, 4), (2, 5))
    assert strings((2, 3), "loops") == ((0, 1, 4, 3), (1, 2, 5, 4))
    assert strings((2, 3), "diagonals") == ((0, 4), (1, 5), (1, 3), (2, 4))
    assert strings((3, 4), "diagonals") == (
        (0, 5, 10),
        (1, 6, 11),
        (2, 7),
        (4, 9),
        (1, 4),
        (2, 5, 8),
        (3, 6, 9),
        (7, 10),
    )
    assert strings((2, 3), "snakes") == ((0, 1, 2, 5, 4, 3), (0, 3, 4, 1, 2, 5))


def test_periodic_rectangle():
    assert strings((2, 3), pbc=True) == strings((2, 3))
    loops = strings((2, 3), "loops", pbc=True)
    assert len(loops) == 6
    assert loops[-1] == (5, 3, 0, 2)  # wraps across both seams
    assert strings((2, 3), "diagonals", pbc=True) == (
        (0, 4, 2, 3, 1, 5),
        (0, 5, 1, 3, 2, 4),
    )
    paths = strings((4, 6), "diagonals", pbc=True)
    assert tuple(map(len, paths)) == (12, 12, 12, 12)
    assert tuple(path[0] for path in paths) == (0, 1, 0, 1)


def test_path_contract():
    for shape, pattern, pbc in product(
        [(1, 1), (2, 2), (3, 5), (1, 2, 3), (2, 3, 4)],
        ["lines", "loops", "diagonals", "snakes"],
        [False, True],
    ):
        paths = strings(shape, pattern, pbc=pbc)
        assert isinstance(paths, tuple)
        assert paths == strings(list(shape), pattern, pbc=pbc)
        for path in paths:
            assert isinstance(path, tuple)
            assert path
            assert len(path) == len(set(path))
            assert all(type(i) is int and 0 <= i < prod(shape) for i in path)


def test_cuboid_lines_and_snakes():
    shape = (2, 3, 4)
    coords = list(product(*map(range, shape)))
    lines = strings(shape)
    assert lines == strings(shape, pbc=True)
    assert Counter(map(len, lines)) == {4: 6, 3: 8, 2: 12}
    for axis in range(3):
        fibers = [path for path in lines if len(path) == shape[axis]]
        assert sorted(i for path in fibers for i in path) == list(range(len(coords)))
        for path in fibers:
            assert [coords[i][axis] for i in path] == list(range(shape[axis]))
            assert len({coords[i][:axis] + coords[i][axis + 1 :] for i in path}) == 1

    snakes = strings(shape, "snakes")
    assert snakes == strings(shape, "snakes", pbc=True)
    assert len(set(snakes)) == factorial(len(shape))
    for path in snakes:
        assert sorted(path) == list(range(len(coords)))
        for i, j in pairwise(path):
            assert sum(abs(a - b) for a, b in zip(coords[i], coords[j])) == 1


def test_all_faces_and_diagonal_bonds():
    # Independently enumerate faces by the coordinate intervals they span.
    for shape, pbc in product([(3, 4), (3, 4, 6)], [False, True]):
        coords = list(product(*map(range, shape)))
        faces = Counter()
        bonds = Counter()
        for a, b in combinations(range(len(shape)), 2):
            for origin in coords:
                if not pbc and (origin[a] == shape[a] - 1 or origin[b] == shape[b] - 1):
                    continue
                corners = []
                for axes in [(), (a,), (a, b), (b,)]:
                    corner = list(origin)
                    for axis in axes:
                        corner[axis] = (corner[axis] + 1) % shape[axis]
                    corners.append(tuple(corner))
                faces[frozenset(corners)] += 1
                for i in (0, 1):
                    bonds[frozenset((corners[i], corners[i + 2]))] += 1

        loops = strings(shape, "loops", pbc=pbc)
        assert Counter(frozenset(coords[i] for i in path) for path in loops) == faces
        for path in loops:
            for i, j in pairwise(path + path[:1]):
                assert sum(a != b for a, b in zip(coords[i], coords[j])) == 1

        diagonals = strings(shape, "diagonals", pbc=pbc)
        actual = Counter()
        for path in diagonals:
            assert len(path) >= 2
            for i, j in pairwise(path + path[:1] if pbc else path):
                actual[frozenset((coords[i], coords[j]))] += 1
        assert actual == bonds


def test_singleton_axis():
    assert strings((1, 3)) == ((0, 1, 2), (0,), (1,), (2,))
    for pattern in ("loops", "diagonals"):
        for pbc in (False, True):
            assert strings((1, 3), pattern, pbc=pbc) == ()
            plane = strings((2, 3), pattern, pbc=pbc)
            assert strings((1, 2, 3), pattern, pbc=pbc) == plane


@pytest.mark.parametrize("shape", [(), (2,), (1, 2, 3, 4), (3, 0), (2, -1, 2)])
def test_bad_shape_value(shape):
    with pytest.raises(ValueError, match="shape"):
        strings(shape)


@pytest.mark.parametrize("shape", [(2, 2.5), (True, 3), ("3", 4)])
def test_bad_shape_type(shape):
    with pytest.raises(TypeError):
        strings(shape)


def test_bad_options():
    with pytest.raises(ValueError, match="unknown string pattern"):
        strings((2, 3), "unknown")
    with pytest.raises(TypeError):
        strings((2, 3), pbc=(True, False))
