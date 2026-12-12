"""Choose lifetimes and independently route each product and copy to a live tier."""

from __future__ import annotations

from collections import defaultdict
from random import Random

import highspy
import numpy as np

from matmul.constructive16.panel_search.donors import UNIT

from .columns import Columns
from .flow import assemble
from .pack import Pack


def segments(c, raw, choices, r, tolerance):
    """Keep promising tiers for each distinct beginning and end of service."""
    cells = set()
    for _, tag, q in choices:
        for a, b, z, w in q.intervals(c.requests[raw]):
            if tag == "original":
                cells.add((a, b, z))
            price = r[(b + UNIT - 1) // UNIT, 1:] - r[(a + UNIT - 1) // UNIT, 1:]
            cost = price + np.arange(1, c.K + 1) * w
            eligible = np.flatnonzero(cost <= cost.min() + tolerance + 1e-8)
            for k in eligible:
                cells.add((a, b, int(k + 1)))
    return sorted(cells)


def recover(cells, paid, requests):
    """Consume an ending lifetime at its last service, resolve other ties by recency."""
    serve = {a: [] for a, b, k in cells}
    if len(serve) != len(cells):
        raise ValueError("Two segments share a birth")
    for t, k in paid:
        eligible = [(b != t, -a) for a, b, z in cells if z == k and a < t <= b]
        if not eligible:
            raise ValueError(f"No supplier for {t} at tier {k}")
        serve[-min(eligible)[1]].append(t)
    for a, b, _ in cells:
        if not serve[a] or b != max(serve[a]):
            raise ValueError("Missing terminal service")
    return assemble([(a, tuple(serve[a]), z) for a, b, z in cells], requests)


class Routes(Columns):
    """Independent per-demand service, with exact terminals and optional births.

    A route is active either for all products of one input or for none.
    Every activated lifetime requires its last reader at the selected tier.
    Every paid reader must see at least one active segment at that tier.
    These rows let integer witnesses recover exact dependencies even when
    several suppliers on the same tier overlap.
    """

    def __init__(
        self, c, choices, r, tolerance=0, width=3, seed=0, reroute=False, raws=32
    ):
        rng = Random(seed)
        selected = rng.sample(range(len(c.plans)), min(raws, len(c.plans)))
        init = [
            [opts[0], *[o for o in opts[1:] if o[1] == "merge"][:2]] for opts in choices
        ]
        Pack.__init__(self, c, init, r, tolerance, width, seed, reroute)
        self.created = True
        self.flex = {}
        extra = []
        row_idx = []
        row_coef = []
        bounds = []
        ptr = [0]
        activates = []
        extra_occupancy = []

        def column(charge=0):
            j = len(self.cost) + len(extra)
            extra.append(charge)
            return j

        def row(positive, negative, equal=False):
            row_idx.extend(positive)
            row_idx.extend(negative)
            row_coef.extend([1] * len(positive))
            row_coef.extend([-1] * len(negative))
            bounds.append(0 if equal else -highspy.kHighsInf)
            ptr.append(len(row_idx))

        for raw in selected:
            opts = segments(c, raw, choices[raw], r, tolerance)
            activate = column()
            activates.append((activate, raw))
            y = {}
            paid = {}
            at = defaultdict(list)
            for a, b, z in opts:
                j = column()
                y[j] = (a, b, z)
                at[a].append(j)
                extra_occupancy.append((j, z, a, b))
            self.flex[raw] = (activate, y, paid)
            issue = {}
            for t, idx in at.items():
                row(idx, [activate], equal=(t == 0))
                if t:
                    issue[t] = idx
            for t in c.requests[raw]:
                issue[t] = [activate]
            for t, required in issue.items():
                cover = defaultdict(list)
                finish = defaultdict(list)
                for j, (a, b, z) in y.items():
                    if a < t <= b:
                        cover[z].append(j)
                    if b == t:
                        finish[z].append(j)
                reads = []
                for z, options in cover.items():
                    x = column(z)
                    paid[x] = (t, z)
                    reads.append(x)
                    row([x], options)
                    if z in finish:
                        row(finish[z], [x])
                row(reads, required, True)
        n = len(extra)
        begin = np.zeros(n + 1, dtype=np.int32)
        for act, raw in activates:
            begin[1 + act - len(self.cost)] = 1
        status = self.h.addCols(
            n,
            extra,
            np.zeros(n),
            np.full(n, highspy.kHighsInf),
            len(activates),
            begin.cumsum(),
            [raw for _, raw in activates],
            np.ones(len(activates)),
        )
        if status != highspy.HighsStatus.kOk:
            raise ValueError(status)
        status = self.h.addRows(
            len(bounds),
            bounds,
            np.zeros(len(bounds)),
            len(row_idx),
            ptr,
            row_idx,
            row_coef,
        )
        if status != highspy.HighsStatus.kOk:
            raise ValueError(status)
        self.eq += len(bounds)
        col, k, a, b = np.asarray(extra_occupancy).T
        self.column = np.r_[np.arange(self.np, len(self.cost)), col]
        self.layer = np.r_[self.k, k]
        self.cost = np.r_[self.cost, extra]
        self.times = np.unique(np.r_[self.times, a, b])
        self.by = {k: np.flatnonzero(self.layer == k) for k in range(1, c.K + 1)}
        self.a = np.searchsorted(self.times, np.r_[self.vstart, a])
        self.b = np.searchsorted(self.times, np.r_[self.vend, b])
        self.seed_points = [
            (int(k), int(np.searchsorted(self.times, t * UNIT, "right")) - 1)
            for t, k in zip(*np.where(np.diff(r, axis=0) > 1e-6))
        ]
        print(
            "routes",
            len(self.flex),
            "inputs",
            len(col),
            "segments",
            n,
            "more vars",
            flush=True,
        )

    def extra(self, x):
        result = []
        for raw, (activate, y, paid) in self.flex.items():
            if x[activate] < 0.5:
                continue
            cells = [key for j, key in y.items() if x[j] > 0.5]
            reads = [key for j, key in paid.items() if x[j] > 0.5]
            q = recover(cells, reads, self.ctx.requests[raw])
            result.append((raw, q, "routes"))
        return result
