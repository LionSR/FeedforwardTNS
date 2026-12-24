"""The order of the moves of a sweep and the partial products that it has to renew.

Every chain keeps one array of partial products: those from the left up to some position and those from
the right behind it. A move at the positions ``p <= q`` of a chain needs the product left of ``p`` and the
one right of ``q``. Moving there from the place of the last move costs one product with a site tensor per
position, so an order is cheap if every chain is visited along its path. For the lines and diagonals of a
lattice this is so when the pairs along the rows are visited row by row, and those along the columns
column by column. Of two snakes one always jumps, by up to twice the length of a row.
"""

from dataclasses import dataclass
from functools import lru_cache
from math import isqrt

import numpy as np


@dataclass(frozen=True, eq=False)
class Schedule:
    """Moves in their order, and for each the chains it changes, as arrays (moves, slots).

    Attributes:
        moves: (moves, 2) sites; both are the same for a move at a single site.
        chain: index of a chain, or -1 for an unused slot.
        first, last: the positions ``p <= q`` of the sites on the chain. They are equal if only one of the
            two sites is on it.
        which: whether the site at ``first`` is the first (0) or second (1) of the move.
        left, right: the product of the positions before ``left`` and of those from ``right`` on are still
            valid.
    """

    moves: np.ndarray
    chain: np.ndarray
    first: np.ndarray
    last: np.ndarray
    which: np.ndarray
    left: np.ndarray
    right: np.ndarray


class _Cursors:
    """Which partial products of every chain are valid."""

    def __init__(self, paths):
        self.where = {}
        for chain, path in enumerate(paths):
            for position, site in enumerate(path):
                if site >= 0:
                    self.where.setdefault(site, []).append((chain, position))
        self.valid = dict.fromkeys(range(len(paths)), (0, 1))

    def visit(self, move, valid):
        """Slots of a move. Updates ``valid``."""
        touched = {}
        for which, site in enumerate(dict.fromkeys(move)):
            for chain, position in self.where.get(site, []):
                touched.setdefault(chain, []).append((position, which))
        slots = []
        for chain, places in touched.items():
            places.sort()
            (first, which), last = places[0], places[-1][0]
            left, right = valid.get(chain, self.valid[chain])
            # What is valid already may reach further than needed.
            left, right = min(left, first), max(right, last + 1)
            slots.append((chain, first, last, which, left, right))
            valid[chain] = first, last + 1
        return slots

    def cost(self, moves):
        valid, total = {}, 0
        for move in moves:
            for _, first, last, _, left, right in self.visit(move, valid):
                total += (first - left) + (right - last - 1) + 2 * (last - first)
        return total


def _orders(moves, sites):
    """Row by row, column by column, and both backwards."""
    width = max(isqrt(sites), 1)
    by_row = sorted(moves)
    by_column = sorted(moves, key=lambda m: (m[0] % width, *m))
    return by_row, by_column, by_row[::-1], by_column[::-1]


@lru_cache(maxsize=32)
def schedule(paths, moves, sweeps=1):
    """Visit every move once per sweep. Pairs with the same displacement stay together.

    Args:
        paths: see ``Chains``.
        moves: pairs of sites, or single sites given as pairs of equal sites.
        sweeps: number of passes over ``moves``.
    """
    sites = 1 + max(map(max, paths))
    groups = {}
    for i, j in moves:
        groups.setdefault(j - i, []).append((i, j))
    cursors = _Cursors(paths)
    order, slots = [], []
    for sweep in range(sweeps):
        for group in list(groups.values())[:: -1 if sweep % 2 else 1]:
            best = min(_orders(group, sites), key=cursors.cost)
            order += best
            slots += [cursors.visit(move, cursors.valid) for move in best]
    width = max(map(len, slots))
    # An unused slot looks like a move at the start of a chain, and renews nothing.
    empty = (-1, 0, 0, 0, 0, 1)
    table = np.array([s + [empty] * (width - len(s)) for s in slots], np.int32)
    return Schedule(np.array(order, np.int32), *np.moveaxis(table, 2, 0))
