"""Cuts, partitions and partition shapes.

Conventions used throughout the package:

* Sites are 0, ..., N-1. A set of sites is a bit mask in which site i is bit N-1-i, so site 0 is
  the most significant bit. A computational-basis string z is the integer whose bit for site i is
  z_i; this is the usual ``np.kron`` ordering (site 0 is the leftmost tensor factor).
* A cut is an unordered nontrivial bipartition {A, A^c}. It is stored as the side A that contains
  site 0. The 2^(N-1) - 1 cuts are indexed by ``mask - 2^(N-1)``.
* z_A is the string that is 0 on A and 1 on A^c; with A the side containing site 0, z_A is the
  integer ``(2^N - 1) ^ A`` and its bit flip is the integer ``A``.
* A cut belongs to a partition if A is a union of whole blocks (no block straddles the cut).
* A shape is an integer partition of N (non-increasing tuple of block sizes).
"""

from __future__ import annotations

from collections.abc import Iterator
from functools import cache
from math import comb

import numpy as np
from numpy.typing import NDArray


def n_cuts(n: int, s: int) -> int:
    """Number of unordered cuts whose smaller side has s sites, 1 <= s <= n // 2."""
    return comb(n, s) // 2 if 2 * s == n else comb(n, s)


def site_mask(i: int, n: int) -> int:
    """Bit mask of site i (site 0 is the most significant bit)."""
    return 1 << (n - 1 - i)


def cut_index(mask: int, n: int) -> int:
    """Index in 0 .. 2^(n-1) - 2 of the cut {A, A^c} given by either side as a mask."""
    full = (1 << n) - 1
    if not mask & site_mask(0, n):
        mask = full ^ mask
    if mask == full or mask == 0:
        raise ValueError("trivial cut")
    return mask - (1 << (n - 1))


@cache
def maximal_shapes(n: int, k: int) -> tuple[tuple[int, ...], ...]:
    """Shapes of the maximal allowed partitions: >= 2 parts, parts <= k, and no two parts mergeable.

    A partition is maximal when its two smallest blocks sum to more than k. Every allowed
    partition refines a maximal one, and the cuts of a coarser partition are a subset of those of a finer
    one, so a cut weighting covers all allowed partitions iff it covers the maximal ones.
    """
    if not 1 <= k <= n - 1:
        raise ValueError(f"need 1 <= k <= N - 1, got N={n}, k={k}")
    out: list[tuple[int, ...]] = []

    def rec(rem: int, maxp: int, parts: list[int]) -> None:
        if rem == 0:
            if len(parts) >= 2 and parts[-1] + parts[-2] > k:
                out.append(tuple(parts))
            return
        for p in range(min(rem, maxp), 0, -1):
            if parts and parts[-1] + p <= k:  # parts[-1] and p would be the two smallest, or smaller ones follow
                break
            parts.append(p)
            rec(rem - p, p, parts)
            parts.pop()

    rec(n, k, [])
    return tuple(out)


def maximal_shape_rows(n: int, k: int) -> Iterator[tuple[tuple[int, ...], NDArray[np.float64]]]:
    """Yield (shape, row) for every maximal shape, in the order of ``maximal_shapes``.

    row: shape (n // 2,), float64, row[s-1] = n_lambda(s) (as ``cut_counts``, exact below 2^53).
    Each row is one NumPy update of its parent's subset-sum polynomial while walking the shape
    tree, so this is much faster than calling ``cut_counts`` per shape and needs no shape list.
    """
    if not 1 <= k <= n - 1:
        raise ValueError(f"need 1 <= k <= N - 1, got N={n}, k={k}")
    h = n // 2
    parts: list[int] = []

    def rec(rem: int, maxp: int, poly: NDArray[np.float64]) -> Iterator[tuple[tuple[int, ...], NDArray[np.float64]]]:
        if rem == 0:
            if len(parts) >= 2 and parts[-1] + parts[-2] > k:
                row = poly[1 : h + 1].copy()
                if n % 2 == 0:
                    row[h - 1] /= 2
                yield tuple(parts), row
            return
        for p in range(min(rem, maxp), 0, -1):
            if parts and parts[-1] + p <= k:
                break
            nxt = poly.copy()
            nxt[p:] += poly[: n + 1 - p]
            parts.append(p)
            yield from rec(rem - p, p, nxt)
            parts.pop()

    poly0 = np.zeros(n + 1)
    poly0[0] = 1.0
    yield from rec(n, k, poly0)


def cut_counts(shape: tuple[int, ...], n: int) -> list[int]:
    """n_lambda(s) for s = 1 .. n // 2: number of cuts of smaller side s that belong to one partition of this shape.

    From the subset-sum polynomial prod_i (1 + z^{lambda_i}), whose coefficient of z^a counts block
    unions of size a (each unordered cut appears as A and as A^c, except at a = n/2 where the two
    sides have equal size and the count is halved). Exact Python integers.
    """
    poly = [1] + [0] * n
    for p in shape:
        poly = [poly[a] + (poly[a - p] if a >= p else 0) for a in range(n + 1)]
    h = n // 2
    c = poly[1 : h + 1]
    if n % 2 == 0:
        c[h - 1] //= 2
    return c


def set_partitions(n: int, k: int) -> Iterator[tuple[int, ...]]:
    """Every set partition of the n sites into >= 2 blocks of size <= k, as a tuple of block masks.

    The first block always contains site 0. There are Bell-number many (n = 10: ~1e5), so this
    is for small n only.
    """

    def rec(rest: list[int]) -> Iterator[list[int]]:
        if not rest:
            yield []
            return
        first, others = rest[0], rest[1:]
        # choose the other members of first's block by a bit pattern over `others`
        for sub in _subsets_up_to(len(others), k - 1):
            block = site_mask(first, n)
            remaining = []
            for t, i in enumerate(others):
                if sub >> t & 1:
                    block |= site_mask(i, n)
                else:
                    remaining.append(i)
            for tail in rec(remaining):
                yield [block, *tail]

    for p in rec(list(range(n))):
        if len(p) >= 2:
            yield tuple(p)


def _subsets_up_to(m: int, r: int) -> list[int]:
    """Bit patterns over m items with at most r ones."""
    return [s for s in range(1 << m) if s.bit_count() <= r]


def owned_cuts(blocks: tuple[int, ...], n: int) -> NDArray[np.int64]:
    """Cut indices (see module docstring) of the 2^(m-1) - 1 cuts that belong to a partition with m blocks.

    ``blocks[0]`` must contain site 0 (as produced by ``set_partitions``).
    """
    masks = np.array([blocks[0]], dtype=np.int64)
    for b in blocks[1:]:
        masks = np.concatenate([masks, masks | b])
    return masks[:-1] - (1 << (n - 1))  # the last union is all blocks: the trivial cut


def shape_of(blocks: tuple[int, ...]) -> tuple[int, ...]:
    """Shape (sorted block sizes) of a partition given by block masks."""
    return tuple(sorted((b.bit_count() for b in blocks), reverse=True))
