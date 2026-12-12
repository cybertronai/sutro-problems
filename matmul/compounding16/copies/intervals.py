"""Price nested input trees on a chosen grid by interval dynamic programming."""

from __future__ import annotations

import numpy as np

from matmul.constructive16.panel_search.donors import UNIT, Plan


def solve_grid(times, slots, rent):
    """Minimize read charges plus gap prices over contiguous descendant blocks.

    Each block beginning at demand i may start a new copy in slots[:,i].
    A persistent node partitions the demand block into direct reads or
    subtrees. Until its last use only the number of such blocks matters for
    its charge. At the last block also charge storage through that child's
    capture time, or through the direct read. This handles terminal-child
    lifetimes, where a node can retire well before its last descendant.
    """
    n, m = times.shape
    tiers = np.arange(1, rent.shape[1], dtype=np.float64)
    rows = np.arange(n)
    before = rent[slots + 1, 1:]
    after = rent[times, 1:]
    price = {}
    prefix = {}
    paid = {}
    part = {}
    last = {}
    for i in range(m):
        prefix[i, i] = np.zeros((n, len(tiers)))
    for length in range(1, m + 1):
        for i in range(m - length + 1):
            j = i + length
            direct = prefix[i, j - 1] + tiers
            current = direct + after[:, j - 1, :]
            accumulated = direct.copy()
            end = np.full_like(direct, j, dtype=np.int16)
            split = end.copy()
            for l in range(i + 1, j):
                child = prefix[i, l] + tiers + price[l, j][:, None]
                at = child + before[:, l, :]
                end[at < current] = l
                split[child < accumulated] = l
                np.minimum(current, at, out=current)
                np.minimum(accumulated, child, out=accumulated)
            cost = current - before[:, i, :]
            z = cost.argmin(axis=1)
            price[i, j] = cost[rows, z]
            paid[i, j] = z
            last[i, j] = end[rows, z]
            # An internal prefix can consist of just one child covering it.
            child = tiers + price[i, j][:, None]
            split[child < accumulated] = i
            prefix[i, j] = np.minimum(accumulated, child)
            part[i, j] = split
    # The root is already resident at time zero. It can copy the entire block.
    child = tiers + price[0, m][:, None] + before[:, 0, :]
    end[child < current] = 0
    rcost = np.minimum(current, child) - rent[0, 1:]
    root = rcost.argmin(axis=1)
    for raw, z0 in enumerate(root):
        births = [0]
        parents = []
        zlist = [int(z0) + 1]
        edges = [-1] * m

        def expand(
            i,
            j,
            u,
            z,
            l,
            *,
            raw=raw,
            births=births,
            parents=parents,
            zlist=zlist,
            edges=edges,
        ):
            actions = []
            while True:
                direct = l == j
                begin = j - 1 if direct else l
                actions.append((direct, begin, j))
                j = begin
                if i == j:
                    break
                l = int(part[i, j][raw, z])
            for direct, a, b in reversed(actions):
                if direct:
                    edges[a] = u
                else:
                    v = len(births)
                    assert v < 64
                    births.append(int(slots[raw, a]) * UNIT + 1 + 64 * raw + v)
                    parents.append(u)
                    z1 = int(paid[a, b][raw])
                    zlist.append(z1 + 1)
                    expand(a, b, v, z1, int(last[a, b][raw]))

        expand(0, m, 0, int(z0), int(end[raw, z0]))
        assert min(edges) >= 0
        q = Plan(tuple(births), tuple(parents), tuple(edges), tuple(zlist))
        yield float(rcost[raw, z0]), q


def grids(c, rent, seed, count):
    rng = np.random.default_rng(seed)
    times = np.asarray(c.requests) // UNIT
    low = np.column_stack([np.zeros(len(times), dtype=int), times[:, :-1]])
    high = times - 1
    earlier = high.copy()
    for raw, q in enumerate(c.plans):
        for t in reversed(q.births[1:]):
            k = np.searchsorted(times[raw], t // UNIT)
            earlier[raw, k] = t // UNIT - 1
    offers = [[] for _ in c.plans]
    for i in range(count):
        if i == 0:
            slots = high
        elif i == 1:
            slots = earlier
        elif i == 2:
            slots = low
        elif i % 2:
            slots = np.where(
                rng.random(times.shape) < 0.6, earlier, rng.integers(low, high + 1)
            )
        else:
            slots = np.where(rng.random(times.shape) < 0.3, low, high)
        for raw, (_, q) in enumerate(solve_grid(times, slots, rent)):
            offers[raw].append(("interval", q))
    return offers
