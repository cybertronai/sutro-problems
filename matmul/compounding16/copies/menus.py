"""Generate input-copy variants without changing the order of arithmetic."""

from __future__ import annotations

from bisect import bisect_left
from collections import Counter, defaultdict
from functools import lru_cache
from itertools import chain
from pathlib import Path
from random import Random

import numpy as np

from matmul.constructive16.panel_search.donors import UNIT, Library, Plan
from matmul.constructive16.tree_pricing.catalogue import compact

from .bridges import bridge, fold

HERE = Path(__file__).resolve().parent
BASE = HERE.parent / "seeds/best_62036.ir"
RENTS = BASE.with_suffix(".rents")
WORK = HERE.parent / "work/copies"


def edits(raw, base, times, modes):
    """Vary a read, a copy, or a short consecutive group of consumers."""
    if "b" in modes:
        yield from bridge(raw, base, times)
    if "h" in modes:
        yield from fold(raw, base, times)
    births, parents, edges, tiers = base.births, base.parent, base.edges, base.tiers
    uses = [[] for _ in births]
    for j, p in enumerate(parents, 1):
        uses[p].append((births[j], -j))
    for j, p in enumerate(edges):
        uses[p].append((times[j], j))
    for src, items in enumerate(uses):
        items.sort()
        for start in range(len(items)):
            for stop in range(start + 1, len(items) + 1):
                if start and stop != len(items) and stop - start > 1:
                    continue
                chosen = items[start:stop]
                moved = chosen[0][0]
                a = list(parents)
                b = list(edges)
                for _, ent in chosen:
                    if ent < 0:
                        a[-ent - 1] = -1
                    else:
                        b[ent] = -1

                def use(v, arr):
                    return tuple(v if x == -1 else x for x in arr)

                if "r" in modes or ("m" in modes and len(chosen) == len(items)):
                    for alt, at in enumerate(births):
                        if alt == src or at >= moved:
                            continue
                        q = Plan(births, use(alt, a), use(alt, b), tiers)
                        yield (
                            "redirect" if len(chosen) < len(items) else "merge",
                            compact(q),
                        )
                if "s" in modes:
                    # Insert a capture either just in time or just after its last sibling.
                    early = items[start - 1][0] if start else births[src]
                    for point in {early, moved - UNIT}:
                        t = point + 1 + 64 * raw
                        if t >= moved or t <= births[src]:
                            continue
                        c = use(len(tiers), a) + (src,)
                        d = use(len(tiers), b)
                        u = births + (t,)
                        order = sorted(range(len(u)), key=u.__getitem__)
                        ix = {v: j for j, v in enumerate(order)}
                        yield (
                            "split",
                            Plan(
                                tuple(u[j] for j in order),
                                tuple(ix[c[j - 1]] for j in order[1:]),
                                tuple(ix[x] for x in d),
                                tuple((tiers + (1,))[j] for j in order),
                            ),
                        )
        if src and "t" in modes:
            parent = parents[src - 1]
            lo = births[parent]
            hi = items[0][0]
            options = {lo, hi - UNIT}
            options.update(t for t, j in uses[parent] if lo < t < hi)
            for x in options:
                t = x + 1 + 64 * raw
                if lo < t < hi:
                    b = list(births)
                    b[src] = t
                    yield "retime", Plan(tuple(b), parents, edges, tiers)


def load_rent(c, path):
    raw = np.zeros((len(c.p.ops) + 3, c.K + 1))
    for line in Path(path).read_text().splitlines():
        z, t, p = line.split()
        if int(t) < len(raw) - 1 and int(z) <= c.K:
            raw[int(t) + 1, int(z)] += float(p)
    return raw.cumsum(0)


def schema(plan, requests):
    """Use read order as a common coordinate system across input trees."""
    return (
        tuple(bisect_left(requests, t) for t in plan.births[1:]),
        plan.parent,
        plan.edges,
    )


def grafts(c, raw, templates):
    base = c.plans[raw]
    req = c.requests[raw]
    byrank = defaultdict(list)
    for t in base.births[1:]:
        byrank[bisect_left(req, t)].append(t)
    for ranks, parents, edges in templates[raw // 256]:
        a = Counter(ranks)
        # Reuse an occupied copy tick if the number of copies into that gap matches.
        # Also try a group captured just before its next arithmetic read.
        for inherit in [True, False]:
            b = [0]
            prev = -1
            for j, k in enumerate(ranks):
                if prev != k:
                    pos = 0
                    prev = k
                if inherit and len(byrank[k]) == a[k]:
                    t = byrank[k][pos]
                else:
                    t = req[k] - UNIT + 1 + 64 * raw + j
                b.append(t)
                pos += 1
            q = Plan(tuple(b), parents, edges, (1,) * len(b))
            if (
                q.births == base.births
                and q.parent == base.parent
                and q.edges == base.edges
            ):
                continue
            yield "graft", q


def menu(c, rent, seed, limit, modes, slack):
    rng = Random(seed)

    @lru_cache(maxsize=300000)
    def rate(a, b, w):
        # A price at g in the parent applies after the original event, before new copies in that gap.
        ia, ib = (a + UNIT - 1) // UNIT, (b + UNIT - 1) // UNIT
        return float(np.min(rent[ib, 1:] - rent[ia, 1:] + unit * w))

    unit = np.arange(1, c.K + 1)

    def value(cells):
        return sum(rate(a, b, w) for a, b, z, w in cells)

    stats = Counter()
    templates = [{}, {}]
    blocks = [[] for _ in c.plans]
    if "d" in modes:
        from .intervals import grids

        blocks = grids(c, rent, seed, min(10, max(3, limit)))
    if "u" in modes:
        from .staged import candidates

        staged = candidates(c, rent, seed, min(3, limit))
        blocks = [x + y for x, y in zip(blocks, staged, strict=True)]
    if "g" in modes:
        for i, q in enumerate(c.plans):
            templates[i // 256][schema(q, c.requests[i])] = None
    for r, base in enumerate(c.plans):
        reference = value(c.cells[r])
        opts = {}
        for tag, q in chain(
            edits(r, base, c.requests[r], modes), grafts(c, r, templates), blocks[r]
        ):
            if q == base:
                continue
            key = tuple((a, b, w) for a, b, z, w in q.intervals(c.requests[r]))
            if key in opts:
                continue
            loss = sum(rate(a, b, w) for a, b, w in key) - reference
            stats["considered"] += 1
            if loss <= slack:
                opts[key] = (loss, rng.random(), tag, q)
                stats["nonpositive" if loss <= 0 else "positive"] += 1
        ranked = sorted(opts.values())
        chosen = ranked[: (limit + 1) // 2]
        tail = ranked[len(chosen) :]
        if tail:
            chosen += rng.sample(tail, min(limit - len(chosen), len(tail)))
        if chosen:
            stats["active_inputs"] += 1
        stats["offers"] += len(chosen)
        stats["optimistic"] += min(0, ranked[0][0]) if ranked else 0
        for loss, _, k, _ in chosen:
            stats[k] += 1
            if loss < 0:
                stats["negative"] += 1
        yield [(0, "original", base)] + [(loss, tag, q) for loss, _, tag, q in chosen]
    print(dict(stats), flush=True)


if __name__ == "__main__":
    ctx = Library(BASE.read_text())
    opts = list(menu(ctx, load_rent(ctx, RENTS), 99, 8, "rts", 0))
