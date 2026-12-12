"""Reprice omitted segment tiers under the joint tree master after cut separation."""

from time import perf_counter

import highspy
import numpy as np

from .pack import Pack


class TierColumns(Pack):
    """Expand tier choices while preserving current tree and sum menus."""

    def offers(self, limit=2600):
        y = np.asarray(self.h.getSolution().row_dual)
        price = np.zeros((len(self.times) + 1, self.ctx.K + 1))
        for (z, pos), d in zip(self.rows, y[self.eq :], strict=True):
            if d < -1e-9:
                price[pos + 1, z] -= d
        price = price.cumsum(axis=0)
        a, b = (
            np.searchsorted(self.times, self.start),
            np.searchsorted(self.times, self.end),
        )
        cost = (
            price[b, 1:]
            - price[a, 1:]
            + self.weights[:, None] * np.arange(1, self.ctx.K + 1)
            + self.penalty
        )
        val = y[self.choice_row] + np.where(
            self.landing_row < 0, 0, y[self.landing_row]
        )
        reduced = cost - val[:, None]
        reduced[self.which, self.k - 1] = np.inf
        i, j = np.where(reduced < -1e-6)
        order = np.argsort(reduced[i, j])[:limit]
        return i[order], j[order] + 1, reduced[i[order], j[order]]

    def append(self, which, z):
        n = len(which)
        starts = [0]
        rows = []
        idx = [[] for _ in range(self.ctx.K + 1)]
        for row, (k, pos) in enumerate(self.rows):
            idx[k].append((pos, self.eq + row))
        table = [np.asarray(sorted(v)).T if v else None for v in idx]
        a = np.searchsorted(self.times, self.start[which])
        b = np.searchsorted(self.times, self.end[which])
        for j, k, left, right in zip(which, z, a, b, strict=True):
            rows.append(self.choice_row[j])
            if self.landing_row[j] >= 0:
                rows.append(self.landing_row[j])
            if table[k] is not None:
                stamps, where = table[k]
                i, h = stamps.searchsorted([left, right])
                rows.extend(where[i:h])
            starts.append(len(rows))
        charge = z * self.weights[which]
        st = self.h.addCols(
            n,
            charge + self.penalty,
            np.zeros(n),
            np.full(n, highspy.kHighsInf),
            len(rows),
            starts,
            rows,
            np.ones(len(rows)),
        )
        if st != highspy.HighsStatus.kOk:
            raise ValueError(st)
        self.cost = np.r_[self.cost, charge]
        self.which = np.r_[self.which, which]
        self.k = np.r_[self.k, z]
        self.vstart = self.start[self.which]
        self.vend = self.end[self.which]
        self.a = np.r_[self.a, a]
        self.b = np.r_[self.b, b]
        self.by = {k: np.flatnonzero(self.k == k) for k in range(1, self.ctx.K + 1)}
        self.seen = set(self.rows)

    def refine(self, x, deadline, rounds, dynamic=False):
        self.generation = []
        fallback = None
        for step in range(rounds):
            if perf_counter() + 2 >= deadline:
                break
            if np.all((x < 1e-6) | (x > 1 - 1e-6)):
                fallback = x
            which, k, rc = self.offers()
            rec = {
                "round": step,
                "offers": len(k),
                "lp": float(self.cost @ x),
                "min_rc": float(min(rc, default=0)),
            }
            self.generation.append(rec)
            print("price tiers", rec, flush=True)
            if not len(k):
                break
            self.append(which, k)
            x = self.optimize(deadline)
            if x is None:
                if fallback is not None:
                    print("using retained integral plan", flush=True)
                    return np.pad(fallback, (0, len(self.cost) - len(fallback)))
                return None
        return x
