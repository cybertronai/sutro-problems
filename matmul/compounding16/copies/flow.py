"""Recombine input trees at common copy events with a set-partitioning LP."""

from collections import Counter

import highspy
import numpy as np

from matmul.constructive16.panel_search.donors import UNIT, Plan
from matmul.submissions.search_64431 import core

from .pack import Pack


def pieces(plan, requests):
    """Produce independently reusable parent nodes, indexed by their birth time."""
    readers = [[] for _ in plan.births]
    for i, t in zip(plan.parent, plan.births[1:], strict=True):
        readers[i].append(t)
    for i, t in zip(plan.edges, requests, strict=True):
        readers[i].append(t)
    for a, d, z in zip(plan.births, readers, plan.tiers, strict=True):
        d.sort()
        assert a < d[0] and len(set(d)) == len(d)
        yield a, tuple(d), z


def assemble(nodes, requests):
    """Recover a topologically sorted plan from a balanced set of selected nodes."""
    born = {}
    source = {}
    tiers = []
    for a, d, z in sorted(nodes):
        if a in born or (a > 0 and a not in source):
            raise ValueError(f"Invalid birth {a}")
        born[a] = len(tiers)
        tiers.append(z)
        for t in d:
            if t <= a or t in source:
                raise ValueError(f"Invalid reader {t}")
            source[t] = born[a]
    births = tuple(born)
    if not births or births[0] != 0 or source.keys() != set(births[1:]) | set(requests):
        raise ValueError("Unbalanced demand")
    return Plan(
        births,
        tuple(source[t] for t in births[1:]),
        tuple(source[t] for t in requests),
        tuple(tiers),
    )


class Flow(Pack):
    """Use one binary variable per input node and charge its selected tier.

    All 16 multiplication reads are mandatory. Each optional copy event must
    be both read and born once or left out entirely. Each reader follows a
    strictly earlier birth, so these rows also enforce a single rooted tree.
    """

    def __init__(self, c, choices, r, tolerance=0, width=3, seed=0, reroute=False):
        if reroute:
            raise ValueError("Choose flow or arithmetic routing independently")
        self.ctx = c
        self.options = choices
        self.h = h = highspy.Highs()
        h.setOptionValue("output_flag", False)
        h.setOptionValue("threads", 1)
        h.setOptionValue("solver", "simplex")
        h.setOptionValue("presolve", "off")
        h.setOptionValue("random_seed", seed)
        segments = []
        preferred = []
        self.original = []
        selected = []
        self.nodes = []
        row = []
        col = []
        coeff = []
        lo = []
        hi = []

        def cons(low=1, high=1):
            lo.append(low)
            hi.append(high)
            return len(lo) - 1

        def term(i, j, c=1):
            row.append(i)
            col.append(j)
            coeff.append(c)

        for raw, opts in enumerate(choices):
            req = c.requests[raw]
            variants = {}
            for _, tag, q in opts:
                for a, d, z in pieces(q, req):
                    if tag == "original":
                        variants[a, d] = z
                    else:
                        variants.setdefault((a, d), 0)
            events = sorted({a for a, d in variants if a})
            born = {0: cons()}
            use = {t: cons() for t in req}
            for t in events:
                use[t] = cons(0, 0)
                born[t] = cons(0, 1)
            for (a, d), pref in variants.items():
                j = len(segments)
                if pref:
                    self.original.append(j)
                    selected.append(born[a])
                self.nodes.append((raw, a, d))
                segments.append((a, d[-1], len(d)))
                preferred.append(pref)
                term(born[a], j)
                if a:
                    term(use[a], j, -1)
                for t in d:
                    term(use[t], j)
        self.np = nseg = len(segments)
        self.fixed = {}
        for v, (a, b, w) in c.lives.items():
            if c.owner[v] < 0:
                self.fixed[v] = len(segments)
                segments.append((a * UNIT, b * UNIT, w))
                preferred.append(c.z[v])
        self.start, self.end, self.weights = np.asarray(segments).T
        self.pref = np.array(preferred)
        tiers = np.arange(1, c.K + 1)
        red = (
            r[(self.end + UNIT - 1) // UNIT, 1:]
            - r[(self.start + UNIT - 1) // UNIT, 1:]
            + tiers * self.weights[:, None]
        )
        red -= red.min(axis=1, keepdims=True)
        allowed = (red <= tolerance + 1e-8) & (
            (self.pref[:, None] == 0) | (np.abs(tiers - self.pref[:, None]) <= width)
        )
        allowed |= self.pref[:, None] == tiers
        which, z = np.where(allowed)
        self.which = which
        self.k = z + 1
        self.vstart = self.start[which]
        self.vend = self.end[which]
        self.cost = np.r_[np.zeros(nseg), self.weights[which] * self.k]
        n = len(self.cost)
        h.addCols(
            n,
            self.cost,
            np.zeros(n),
            np.full(n, highspy.kHighsInf),
            0,
            np.zeros(n + 1, np.int32),
            [],
            [],
        )
        order = np.argsort(row, kind="stable")
        offsets = np.r_[0, np.bincount(row, minlength=len(lo)).cumsum()]
        h.addRows(
            len(lo),
            lo,
            hi,
            len(col),
            offsets,
            np.asarray(col)[order],
            np.asarray(coeff)[order],
        )
        # Every active segment gets one tier, arithmetic segments are mandatory.
        rows = np.r_[np.arange(nseg), which]
        cols = np.arange(n)
        coeff = np.r_[-np.ones(nseg), np.ones(len(which))]
        ix = np.argsort(rows, kind="stable")
        offsets = np.r_[0, np.bincount(rows, minlength=len(segments)).cumsum()]
        rhs = np.r_[np.zeros(nseg), np.ones(len(self.fixed))]
        h.addRows(len(rhs), rhs, rhs, n, offsets, cols[ix], coeff[ix])
        self.eq = len(lo) + len(rhs)
        self.previous = np.r_[
            self.original, nseg + np.flatnonzero(self.pref[which] == self.k)
        ]
        self.basis_rows = np.r_[selected, len(lo) + np.flatnonzero(self.pref)]
        self.times = np.unique(np.r_[self.start, self.end])
        self.a = np.searchsorted(self.times, self.vstart)
        self.b = np.searchsorted(self.times, self.vend)
        self.by = {k: np.flatnonzero(self.k == k) for k in range(1, c.K + 1)}
        self.rows = []
        self.seen = set()
        self.hist = []
        self.seed_points = [
            (int(k), int(np.searchsorted(self.times, t * UNIT, "right")) - 1)
            for t, k in zip(*np.where(np.diff(r, axis=0) > 1e-6))
        ]
        print("flow", nseg, "nodes", len(segments), "segments", n, "vars", flush=True)

    def stamps(self, x):
        return [
            self.nodes[j][1]
            for j in np.flatnonzero(x[: self.np] > 0.5)
            if self.nodes[j][1]
        ]

    def realize(self, x):
        if self.violations(x):
            raise ValueError("Capacity violated")
        tiers = {
            self.which[j]: int(self.k[j]) for j in np.flatnonzero(x[self.np :] > 0.5)
        }
        chosen = [[] for _ in self.ctx.plans]
        for j in np.flatnonzero(x[: self.np] > 0.5):
            raw, a, d = self.nodes[j]
            chosen[raw].append((a, d, tiers[j]))
        edits = {}
        tags = Counter()
        for raw, nodes in enumerate(chosen):
            q = assemble(nodes, self.ctx.requests[raw])
            if q == self.ctx.plans[raw]:
                continue
            edits[raw] = q
            for _, tag, b in self.options[raw]:
                if (b.births, b.parent, b.edges) == (q.births, q.parent, q.edges):
                    tags[tag] += 1
                    break
            else:
                tags["recombined"] += 1
        body = self.ctx.build(edits, {v: tiers[i] for v, i in self.fixed.items()})
        score = core.assignment_score(core.parse_ir(body))
        if score != round(self.cost @ x):
            raise AssertionError((score, self.cost @ x))
        return body, score, dict(tags)
