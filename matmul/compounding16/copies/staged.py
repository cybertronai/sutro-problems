"""Price new nested staging trees with multiple possible captures per demand."""

from __future__ import annotations

from bisect import bisect_left

import numpy as np

from matmul.constructive16.panel_search.donors import UNIT, Plan


def solve(times, slots, rent):
    """Solve each raw's interval-tree problem on an ordered microtick grid.

    The first slot of the first demand is the original input at time zero.
    A child can start in a later slot of its parent's first request gap, so
    the tree may move a value across tiers without consuming any product.
    """
    n, m, g = slots.shape
    if not (
        np.all(slots[:, 0, 0] == 0)
        and np.all(np.diff(slots, axis=2) > 0)
        and np.all(slots[:, :, -1] < times)
        and np.all(slots[:, 1:, 0] > times[:, :-1])
    ):
        raise ValueError("Capture grid must be increasing between consecutive requests")
    tiers = np.arange(1, rent.shape[1], dtype=np.float64)
    rows = np.arange(n)
    before = rent[(slots + UNIT - 1) // UNIT, 1:]
    after = rent[(times + UNIT - 1) // UNIT, 1:]
    prefix = {}
    paid = {}
    part = {}
    last = {}
    cheap = {}
    first = {}
    terminal = {}
    stop = {}
    for i in range(m):
        prefix[i, i] = np.zeros((n, g, len(tiers)))
    for length in range(1, m + 1):
        for i in range(m - length + 1):
            j = i + length
            direct = prefix[i, j - 1] + tiers
            current = direct + after[:, j - 1, None, :]
            accumulated = direct.copy()
            end = np.full_like(direct, -1, dtype=np.int16)
            split = end.copy()
            for l in range(i + 1, j):
                prior = prefix[i, l] + tiers
                cost = prior + terminal[l, j][:, None, :]
                end = np.where(cost < current, stop[l, j][:, None, :], end)
                np.minimum(current, cost, out=current)
                cost = prior + cheap[l, j][:, None, None]
                split = np.where(cost < accumulated, first[l, j][:, None, None], split)
                np.minimum(accumulated, cost, out=accumulated)
            # Charge a child covering the complete block only at a later slot.
            # Reverse order makes the optimal subproblem for that child available.
            z = np.zeros((n, g), dtype=np.int16)
            chosen = z.copy()
            best = np.full((n, len(tiers)), np.inf)
            when = np.zeros_like(best, dtype=np.int16)
            plain = np.full(n, np.inf)
            at = np.zeros(n, dtype=np.int16)
            for h in range(g - 1, -1, -1):
                child = best + tiers
                end[:, h] = np.where(child < current[:, h], when, end[:, h])
                cost = np.minimum(child, current[:, h]) - before[:, i, h]
                z[:, h] = cost.argmin(axis=1)
                chosen[:, h] = end[rows, h, z[:, h]]
                value = cost[rows, z[:, h]]
                child = plain[:, None] + tiers
                split[:, h] = np.where(
                    child < accumulated[:, h], at[:, None], split[:, h]
                )
                np.minimum(accumulated[:, h], child, out=accumulated[:, h])
                capture = before[:, i, h] + value[:, None]
                when[capture < best] = i * g + h
                np.minimum(best, capture, out=best)
                at[value < plain] = i * g + h
                np.minimum(plain, value, out=plain)
            paid[i, j] = z
            last[i, j] = chosen
            part[i, j] = split
            prefix[i, j] = accumulated
            cheap[i, j] = plain
            first[i, j] = at
            terminal[i, j] = best
            stop[i, j] = when
    for raw, price in enumerate(value):
        births = []
        parents = []
        zlist = []
        edges = [-1] * m

        def expand(
            i,
            j,
            h,
            parent,
            *,
            raw=raw,
            births=births,
            parents=parents,
            zlist=zlist,
            edges=edges,
        ):
            v = len(births)
            births.append(int(slots[raw, i, h]))
            if v:
                parents.append(parent)
            z = int(paid[i, j][raw, h])
            zlist.append(z + 1)
            final = int(last[i, j][raw, h])
            actions = []
            while True:
                begin = j - 1 if final < 0 else final // g
                actions.append((final, begin, j))
                j = begin
                if i == j:
                    break
                final = int(part[i, j][raw, h, z])
            for action, a, b in reversed(actions):
                if action < 0:
                    edges[a] = v
                else:
                    expand(a, b, action % g, v)

        expand(0, m, 0, -1)
        assert min(edges) >= 0
        q = Plan(tuple(births), tuple(parents), tuple(edges), tuple(zlist))
        yield float(price), q


def candidates(c, rent, seed, count):
    rng = np.random.default_rng(seed)
    times = np.asarray(c.requests, dtype=np.int64)
    low = np.column_stack([np.zeros(len(times), dtype=int), times[:, :-1]]) // UNIT
    high = times // UNIT - 1
    offsets = 64 * np.arange(len(times))[:, None, None] + np.arange(1, 9)
    original = {}
    for raw, q in enumerate(c.plans):
        for t in q.births[1:]:
            k = bisect_left(c.requests[raw], t)
            original.setdefault((raw, k), []).append(t)
    offers = [[] for _ in c.plans]
    for j in range(count):
        fractions = (
            np.linspace(0, 1, 8)
            if j == 0
            else np.sort(rng.uniform(size=(*times.shape, 8)), axis=-1)
        )
        ticks = low[:, :, None] + np.rint((high - low)[:, :, None] * fractions).astype(
            int
        )
        slots = ticks * UNIT + offsets
        slots[:, 0, 0] = 0
        # Slot by slot, insert old captures when they are compatible with this gap.
        for key, births in original.items():
            n = min(5, len(births))
            slots[key][1 : 1 + n] = births[:n]
        slots.sort(axis=-1)
        for raw, (_, plan) in enumerate(solve(times, slots, rent)):
            offers[raw].append(("staged", plan))
    return offers
