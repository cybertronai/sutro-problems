"""Generate fully tiered tree columns from the current relaxation's dual prices."""

from __future__ import annotations

from collections import Counter
from dataclasses import replace
from time import perf_counter

import highspy
import numpy as np

from matmul.constructive16.panel_search.donors import UNIT

from .intervals import grids
from .pack import Pack


class Pool:
    """Factor equal segments before repeatedly pricing a large menu."""

    def __init__(self, c, options):
        self.plans = []
        ref = []
        offset = []
        segments = {}
        owners = []
        for raw, choices in enumerate(options):
            for _, tag, q in choices:
                owners.append(raw)
                self.plans.append((raw, tag, q))
                offset.append(len(ref))
                for a, b, _, w in q.intervals(c.requests[raw]):
                    ref.append(segments.setdefault((a, b, w), len(segments)))
        self.ref = np.asarray(ref)
        self.offset = np.asarray(offset)
        self.owners = np.asarray(owners)
        self.start, self.end, self.weights = np.asarray(list(segments)).T
        self.tiers = np.arange(1, c.K + 1)

    def price(self, pi, prices, times, penalty, limit=1):
        a, b = np.searchsorted(times, self.start), np.searchsorted(times, self.end)
        cost = prices[b, 1:] - prices[a, 1:] + self.weights[:, None] * self.tiers
        z = cost.argmin(axis=1)
        full = np.add.reduceat(cost[np.arange(len(z)), z][self.ref], self.offset)
        rc = full + penalty - pi[self.owners]
        hits = np.flatnonzero(rc < -1e-6)
        count = Counter()
        for j in hits[np.argsort(rc[hits])]:
            raw, tag, q = self.plans[j]
            if count[raw] >= limit:
                continue
            count[raw] += 1
            ix = self.ref[self.offset[j] : self.offset[j] + len(q.births)]
            yield float(rc[j]), raw, replace(q, tiers=tuple(map(int, z[ix] + 1))), tag


class Columns(Pack):
    """Continuous master with cut separation and a restricted pricing oracle.

    The initial columns allow independent tiers for original plans and up to
    three low-priced merges. Additional columns bind a whole plan and all its
    tiers. A column's contribution to a capacity row can exceed one when two
    copies of the same input are simultaneously live on a tier.
    """

    def __init__(self, c, choices, r, tolerance=0, width=3, seed=0, reroute=False):
        base = [
            [opts[0], *[o for o in opts[1:] if o[1] == "merge"][:3]] for opts in choices
        ]
        super().__init__(c, base, r, tolerance, width, seed, reroute)
        self.first = len(self.cost)
        self.pool = Pool(c, choices)
        self.created = []
        self.generation = []
        self.column = np.arange(self.np, self.first)
        self.layer = self.k.copy()
        self.seed = seed

    def usage(self, x, ix):
        return x[self.column[ix]]

    def occupants(self, variables):
        if self.created:
            return np.unique(self.column[variables], return_counts=True)
        return super().occupants(variables)

    def extra(self, x):
        return [self.created[j] for j in np.flatnonzero(x[self.first :] > 0.5)]

    def dual(self):
        y = np.asarray(self.h.getSolution().row_dual)
        price = np.zeros((len(self.times) + 1, self.ctx.K + 1))
        for (z, pos), d in zip(self.rows, y[self.eq :], strict=True):
            if d < -1e-9:
                price[pos + 1, z] -= d
        return y[: len(self.ctx.plans)], price.cumsum(axis=0)

    def append(self, offers):
        idx = {}
        for i, (k, pos) in enumerate(self.rows):
            idx.setdefault(k, []).append((self.times[pos], self.eq + i))
        table = {k: np.asarray(sorted(v)).T for k, v in idx.items()}
        costs = []
        start = [0]
        rows = []
        vals = []
        additions = []
        for _, raw, q, tag in offers:
            newcol = len(self.cost) + len(costs)
            col = Counter({raw: 1})
            charge = 0
            for a, b, k, w in q.intervals(self.ctx.requests[raw]):
                charge += k * w
                additions.append((newcol, k, a, b))
                if k in table:
                    stamps, where = table[k]
                    i, j = stamps.searchsorted([a, b])
                    col.update(where[i:j])
            costs.append(charge)
            rows.extend(col)
            vals.extend(col.values())
            start.append(len(rows))
            self.created.append((raw, q, tag))
        costs = np.asarray(costs, dtype=float)
        n = len(costs)
        status = self.h.addCols(
            n,
            costs + self.penalty,
            np.zeros(n),
            np.full(n, highspy.kHighsInf),
            len(rows),
            start,
            rows,
            vals,
        )
        if status != highspy.HighsStatus.kOk:
            raise ValueError(status)
        self.cost = np.r_[self.cost, costs]
        col, k, a, b = np.asarray(additions).T
        self.column = np.r_[self.column, col]
        self.layer = np.r_[self.layer, k]
        times = np.unique(np.r_[self.times, a, b])
        remap = np.searchsorted(times, self.times)
        self.a = np.r_[remap[self.a], np.searchsorted(times, a)]
        self.b = np.r_[remap[self.b], np.searchsorted(times, b)]
        self.rows = [(z, int(remap[p])) for z, p in self.rows]
        # Previously redundant capacities may now be violated.
        self.seen = set(self.rows)
        self.times = times
        self.by = {k: np.flatnonzero(self.layer == k) for k in range(1, self.ctx.K + 1)}

    def refine(self, x, deadline, rounds, dynamic):
        fallback = None
        for step in range(rounds):
            if perf_counter() + 2 >= deadline:
                break
            if np.all((x < 1e-6) | (x > 1 - 1e-6)):
                fallback = x
            pi, price = self.dual()
            offers = list(self.pool.price(pi, price, self.times, self.penalty))
            if dynamic:
                # The grid generator approximates prices within each instruction.
                # Reprice its proposals at exact subevents before adding columns.
                t = np.arange(len(self.ctx.p.ops) + 3) * UNIT
                r = price[np.searchsorted(self.times, t)]
                blocks = grids(self.ctx, r, self.seed + step, 3 if step == 0 else 4)
                fresh = Pool(
                    self.ctx, [[(0, tag, q) for tag, q in opts] for opts in blocks]
                )
                offers += list(fresh.price(pi, price, self.times, self.penalty))
            best = {}
            for row in sorted(offers, key=lambda x: x[0]):
                best.setdefault(row[1], row)
            offers = list(best.values())
            stats = {
                "round": step,
                "offers": len(offers),
                "min_rc": min((o[0] for o in offers), default=0),
                "lp": float(self.cost @ x),
                "types": dict(Counter(o[3] for o in offers)),
            }
            print("price", stats, flush=True)
            self.generation.append(stats)
            if not offers:
                break
            self.append(offers)
            x = self.optimize(deadline)
            if x is None:
                if fallback is not None:
                    print("using retained integral plan", flush=True)
                    return np.pad(fallback, (0, len(self.cost) - len(fallback)))
                return None
        return x
