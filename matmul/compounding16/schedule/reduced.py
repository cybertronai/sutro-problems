"""Warm-start the interval LP with a reduced-cost objective and explicit capacity slacks."""

from __future__ import annotations

from collections import Counter

import highspy
import numpy as np

from .wide import Joint, U


class Repriced(Joint):
    """Reuse a feasible coloring and the parent's time-dependent prices.

    If a column covers a cut with nonnegative price r we add r to its cost.
    To leave the objective identical we charge r for each unused slot there
    and subtract r times the capacity constant. The same cancellation on each
    interval equality moves its cheapest tier cost to the rewrite variable.
    """

    def seed(self, bonus=None, penalty=0, mode="priced"):
        n = len(self.cost)
        if bonus is None:
            bonus = np.zeros(self.np)
        self.bonus = np.asarray(bonus)
        self.penalty = penalty
        cost = self.cost + penalty
        cost[self.previous] = self.cost[self.previous]
        cost[: self.np] -= bonus
        h = self.h
        if mode != "priced":
            self.cut(self.seed_points)
            self.basis_rows = np.arange(self.frame.n)
            self.initialize(0, mode)
            self.penalty = penalty
            h.changeColsCost(n, np.arange(n), cost)
            return
        f = self.frame
        rates = Counter()
        for t, k in zip(*np.where(np.diff(f.rent, axis=0) > 1e-8)):
            j = int(np.searchsorted(self.times, t * U, "right")) - 1
            rates[int(k), j] += f.rent[t + 1, k] - f.rent[t, k]
        off = 0.0
        ptr = [0]
        bounds = []
        indices = []
        rates_used = []
        first = h.getNumRow()
        self.seen.update(rates)
        local = np.zeros(len(self.which))
        for (k, pos), r in rates.items():
            ix = self.by[k]
            active = ix[(self.a[ix] <= pos) & (pos < self.b[ix])]
            if not len(active):
                continue
            local[active] += r
            off -= r * (2 * k - 1)
            bounds.append(2 * k - 1)
            rates_used.append(r)
            indices.append(active + self.np)
            ptr.append(ptr[-1] + len(active))
            self.rows.append((k, pos))
        m = len(bounds)
        if m:
            h.addRows(
                m,
                bounds,
                bounds,
                ptr[-1],
                ptr,
                np.concatenate(indices),
                np.ones(ptr[-1]),
            )
            h.addCols(
                m,
                rates_used,
                np.zeros(m),
                np.full(m, highspy.kHighsInf),
                m,
                np.arange(m + 1),
                np.arange(first, first + m),
                np.ones(m),
            )
        costs = self.cost[self.np :] + local
        cheapest = np.full(len(self.pref), np.inf)
        np.minimum.at(cheapest, self.which, costs)
        assert np.all(np.isfinite(cheapest))
        cost[self.np :] += local - cheapest[self.which]
        off += sum(cheapest[: f.n])
        for i, q in enumerate(self.offers):
            cost[i] += sum(cheapest[j] for j in self.refs[i].values()) - sum(
                cheapest[j] for j in q.removed
            )
        h.changeObjectiveOffset(off)
        h.changeColsCost(n, np.arange(n), cost)
        bs = highspy.HighsBasisStatus
        basis = highspy.HighsBasis()
        cols = [bs.kLower] * (n + m)
        for i in self.previous:
            cols[i] = bs.kBasic
        rows = [bs.kBasic] * h.getNumRow()
        for i in range(f.n):
            rows[i] = bs.kUpper
        # The old witness may have holes at a cut if a stale price file
        # is deliberately supplied as a proposal heuristic.
        for i in range(m):
            rows[first + i] = bs.kUpper
            cols[n + i] = bs.kBasic
        basis.col_status = cols
        basis.row_status = rows
        assert h.setBasis(basis) == highspy.HighsStatus.kOk
        h.setOptionValue("simplex_strategy", 4)

    def optimize(self, deadline):
        x = super().optimize(deadline)
        if x is None:
            return
        x = x[: len(self.cost)]
        direct = (
            self.cost @ x
            - self.bonus @ x[: self.np]
            + self.penalty * (x.sum() - x[self.previous].sum())
        )
        assert abs(self.h.getObjectiveValue() - direct) < 1e-4, (
            self.h.getObjectiveValue(),
            direct,
        )
        # New capacity cuts can make the latest basis infeasible, and the
        # dual simplex method is effective when a rounding step removes columns.
        self.h.setOptionValue("simplex_strategy", 1)
        return x
