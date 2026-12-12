"""Pack candidate copy trees while allowing each shared lifetime its own tier."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from dataclasses import replace
from pathlib import Path
from time import perf_counter

import highspy
import numpy as np

from matmul.compounding16.archive import submit
from matmul.constructive16.panel_search.donors import UNIT, Library
from matmul.submissions.search_64431 import core

from . import trees
from .menus import BASE, RENTS, WORK, load_rent, menu


class Pack:
    def __init__(self, c, choices, r, tolerance=0, width=3, seed=0, reroute=False):
        self.ctx = c
        self.options = choices
        self.h = highspy.Highs()
        h = self.h
        h.setOptionValue("output_flag", False)
        h.setOptionValue("threads", 1)
        h.setOptionValue("solver", "simplex")
        h.setOptionValue("presolve", "off")
        h.setOptionValue("random_seed", seed)
        segments = []
        plan_refs = []
        owner = []
        groups = []
        preferred = []
        self.original = []
        self.fixed = {}
        self.refs = []
        self.tags = []
        self.sources = []
        for raw, opts in enumerate(choices):
            start = len(self.refs)
            ids = {}
            for loss, tag, plan in opts:
                refs = []
                idx = len(self.refs)
                self.sources.append((raw, plan))
                self.tags.append(tag)
                for a, b, z, w in plan.intervals(c.requests[raw]):
                    if (a, b, w) not in ids:
                        ids[a, b, w] = len(segments)
                        segments.append((a, b, w))
                        preferred.append(z if tag == "original" else 0)
                    j = ids[a, b, w]
                    refs.append(j)
                    plan_refs.append(idx)
                    owner.append(j)
                if len(refs) != len(plan.births):
                    raise AssertionError("Unused node in menu")
                self.refs.append(refs)
                if tag == "original":
                    self.original.append(idx)
            groups.append(len(self.refs) - start)
        n_input = len(segments)
        for v, (a, b, w) in c.lives.items():
            if c.owner[v] < 0:
                self.fixed[v] = len(segments)
                segments.append((a * UNIT, b * UNIT, w))
                preferred.append(c.z[v])
        self.reduction = reroute
        self.route = {}
        landing = []
        if reroute:
            for v, ends in trees.alternatives(c).items():
                a, b, w = c.lives[v]
                assert w == 1
                self.route[v] = [(b, self.fixed[v])]
                for end in ends:
                    if end == b:
                        continue
                    self.route[v].append((end, len(segments)))
                    segments.append((a * UNIT, end * UNIT, 1))
                    preferred.append(0)
            for v in self.fixed:
                if v not in self.route:
                    self.route[v] = [(c.lives[v][1], self.fixed[v])]
        self.start, self.end, self.weights = np.asarray(segments).T
        self.pref = np.array(preferred)
        self.np = npl = len(self.refs)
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
        self.cost = np.r_[np.zeros(npl), self.weights[which] * self.k]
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
        first = np.array([0, *np.cumsum(groups)])
        h.addRows(
            len(groups),
            np.ones(len(groups)),
            np.ones(len(groups)),
            npl,
            first,
            np.arange(npl),
            np.ones(npl),
        )
        representative = np.arange(len(segments))
        if reroute:
            for v, arcs in self.route.items():
                for end, j in arcs:
                    representative[j] = self.fixed[v]
        rows = np.r_[owner, representative[which]].astype(int)
        cols = np.r_[plan_refs, npl + np.arange(len(which))]
        coeff = np.r_[-np.ones(len(owner)), np.ones(len(which))]
        ix = np.argsort(rows, kind="stable")
        offsets = np.r_[
            0, np.bincount(rows, minlength=n_input + len(self.fixed)).cumsum()
        ]
        rhs = np.r_[np.zeros(n_input), np.ones(len(self.fixed))]
        h.addRows(len(rhs), rhs, rhs, len(cols), offsets, cols[ix], coeff[ix])
        self.eq = len(groups) + len(rhs)
        self.choice_row = len(groups) + representative
        self.landing_row = np.full(len(segments), -1)
        if reroute:
            capacity = Counter()
            for v, arcs in self.route.items():
                if len(arcs) > 1:
                    capacity[c.lives[v][1]] += 1
                    for end, j in arcs:
                        landing.append((end, j))
            if capacity:
                rank = {t: j for j, t in enumerate(capacity)}
                sinks = np.full(len(segments), -1)
                for end, j in landing:
                    sinks[j] = rank[end]
                    self.landing_row[j] = self.eq + rank[end]
                idx = np.flatnonzero(sinks[which] >= 0)
                bucket = sinks[which[idx]]
                order = np.argsort(bucket, kind="stable")
                ptr = np.r_[0, np.bincount(bucket, minlength=len(capacity)).cumsum()]
                rhs = list(capacity.values())
                h.addRows(
                    len(rhs),
                    rhs,
                    rhs,
                    len(idx),
                    ptr,
                    npl + idx[order],
                    np.ones(len(idx)),
                )
                self.eq += len(rhs)
        self.previous = np.r_[
            self.original, npl + np.flatnonzero(self.pref[which] == self.k)
        ]
        self.basis_rows = np.r_[
            np.arange(len(groups)), len(groups) + np.flatnonzero(self.pref)
        ]
        self.times = np.unique(np.r_[self.start, self.end])
        self.a = np.searchsorted(self.times, self.vstart)
        self.b = np.searchsorted(self.times, self.vend)
        self.by = {k: np.flatnonzero(self.k == k) for k in range(1, c.K + 1)}
        self.rows = []
        self.seen = set()
        self.cuts = {}
        self.hist = []
        self.seed_points = [
            (int(k), int(np.searchsorted(self.times, t * UNIT, "right")) - 1)
            for t, k in zip(*np.where(np.diff(r, axis=0) > 1e-6))
        ]
        print(
            "master",
            len(groups),
            "groups",
            npl,
            "trees",
            len(segments),
            "segments",
            n,
            "vars",
            flush=True,
        )

    def initialize(self, penalty=0, warm="cold"):
        """Break expensive rent ties and optionally seed a feasible simplex basis."""
        self.penalty = penalty
        if penalty:
            c = self.cost + penalty
            c[self.previous] = self.cost[self.previous]
            self.h.changeColsCost(len(c), np.arange(len(c)), c)
        if warm == "cold":
            return
        h = self.h
        bs = highspy.HighsBasisStatus
        basis = highspy.HighsBasis()
        cols = [bs.kLower] * len(self.cost)
        for i in self.previous:
            cols[i] = bs.kBasic
        rows = [bs.kBasic] * h.getNumRow()
        for i in self.basis_rows:
            rows[i] = bs.kUpper
        assert len(self.previous) == len(self.basis_rows)
        basis.col_status = cols
        basis.row_status = rows
        assert h.setBasis(basis) == highspy.HighsStatus.kOk
        h.setOptionValue("simplex_strategy", 4 if warm == "primal" else 1)

    def occupants(self, variables):
        return variables + self.np, np.ones(len(variables))

    def usage(self, x, ix):
        return x[self.np + ix]

    def cut(self, points):
        bounds = []
        indices = []
        values = []
        ptr = [0]
        for k, pos in points:
            if (k, pos) in self.seen:
                continue
            self.seen.add((k, pos))
            ix = self.by[k]
            active = ix[(self.a[ix] <= pos) & (pos < self.b[ix])]
            if len(active) <= 2 * k - 1:
                continue
            self.rows.append((k, pos))
            variables, weights = self.occupants(active)
            indices.append(variables)
            values.append(weights)
            bounds.append(2 * k - 1)
            ptr.append(ptr[-1] + len(variables))
        if not bounds:
            return 0
        self.h.addRows(
            len(bounds),
            np.full(len(bounds), -highspy.kHighsInf),
            bounds,
            ptr[-1],
            ptr,
            np.concatenate(indices),
            np.concatenate(values),
        )
        return len(bounds)

    def violations(self, x, cap=120):
        out = []
        for k, ix in self.by.items():
            use = self.usage(x, ix)
            occ = np.cumsum(
                np.bincount(self.a[ix], weights=use, minlength=len(self.times))
                - np.bincount(self.b[ix], weights=use, minlength=len(self.times))
            )
            bad = np.flatnonzero(occ > 2 * k - 1 + 1e-6)
            if not len(bad):
                continue
            runs = np.split(bad, np.flatnonzero(np.diff(bad) > 1) + 1)
            select = [int(g[np.argmax(occ[g])]) for g in runs]
            if len(select) < cap:
                select += list(
                    map(int, bad[:: max(1, len(bad) // (cap - len(select)))])
                )
            out.extend((k, j) for j in sorted(set(select), key=lambda j: -occ[j])[:cap])
        return out

    def optimize(self, deadline):
        while perf_counter() < deadline:
            self.h.setOptionValue(
                "time_limit", self.h.getRunTime() + deadline - perf_counter()
            )
            self.h.run()
            if self.h.getModelStatus() != highspy.HighsModelStatus.kOptimal:
                print(self.h.getModelStatus(), flush=True)
                return None
            sol = self.h.getSolution()
            x = np.asarray(sol.col_value)
            bad = self.violations(x)
            info = {
                "lp": round(self.h.getObjectiveValue(), 5),
                "cuts": len(self.rows),
                "violated": len(bad),
                "frac": int(np.sum((x > 1e-6) & (x < 1 - 1e-6))),
                "frac_plans": int(
                    np.sum((x[: self.np] > 1e-6) & (x[: self.np] < 1 - 1e-6))
                ),
                "switched": int(np.sum(x[self.original] < 1 - 1e-6)),
            }
            self.hist.append(info)
            if len(self.hist) % 5 == 1 or not bad:
                print(info, flush=True)
            if not bad:
                return x
            if self.cut(bad) == 0:
                raise ValueError("Repeated violated cut")
        return None

    def extra(self, x):
        return []

    def stamps(self, x):
        return [
            a
            for j in np.flatnonzero(x[: self.np] > 0.5)
            for a in self.sources[j][1].births[1:]
        ] + [a for _, q, _ in self.extra(x) for a in q.births[1:]]

    def emit_prices(self, x, path):
        # Push capacity prices onto the gaps retained by the chosen witness.
        stamps = [0] + [
            j * UNIT
            for j, op in enumerate(self.ctx.p.ops, 1)
            if self.ctx.owner[op.dest] < 0
        ]
        stamps.extend(self.stamps(x))
        assert len(stamps) == len(set(stamps))
        dual = np.asarray(self.h.getSolution().row_dual)[self.eq :]
        gaps = np.searchsorted(sorted(stamps), self.times, side="right") - 1
        table = Counter()
        for (z, pos), d in zip(self.rows, dual, strict=True):
            if d < -1e-8:
                table[z, int(gaps[pos])] -= d
        path.write_text(
            "".join(f"{z} {t} {x:.7g}\n" for (z, t), x in sorted(table.items()))
        )

    def realize(self, x):
        if self.violations(x):
            raise ValueError("Capacity violated")
        tiers = {}
        for j in np.flatnonzero(x[self.np : self.np + len(self.which)] > 0.5):
            tiers[self.which[j]] = int(self.k[j])
        edits = {}
        tags = []
        for j in np.flatnonzero(x[: self.np] > 0.5):
            raw, q = self.sources[j]
            q = replace(q, tiers=tuple(tiers[i] for i in self.refs[j]))
            if q != self.ctx.plans[raw]:
                edits[raw] = q
                tags.append(self.tags[j])
        extra = self.extra(x)
        for raw, q, tag in extra:
            edits[raw] = q
            tags.append(tag)
            if tag != "routes":
                tags.append("priced")
        assert len(np.flatnonzero(x[: self.np] > 0.5)) + len(extra) == 512
        restore = []
        if self.reduction:
            arithmetic = {}
            landing = {}
            for v, arcs in self.route.items():
                picked = [pair for pair in arcs if pair[1] in tiers]
                assert len(picked) == 1
                end, i = picked[0]
                arithmetic[v] = tiers[i]
                if end <= len(self.ctx.p.ops):
                    landing.setdefault(end, []).append(v)
            restore, changed = trees.apply(self.ctx, landing)
            tags.extend(["sum"] * changed)
        else:
            arithmetic = {v: tiers[i] for v, i in self.fixed.items()}
        try:
            body = self.ctx.build(edits, arithmetic)
        finally:
            for i, op in restore:
                self.ctx.p.ops[i] = op
        score = core.assignment_score(core.parse_ir(body))
        if score != round(self.cost @ x):
            raise AssertionError((score, self.cost @ x))
        return body, score, dict(Counter(tags))

    def rounded(self, x, deadline):
        for i in range(60):
            frac = np.flatnonzero((x > 1e-6) & (x < 1 - 1e-6))
            if not len(frac):
                return x
            if perf_counter() >= deadline:
                break
            eligible = np.setdiff1d(frac, self.previous)
            if len(eligible) == 0:
                break
            trees = eligible[eligible < self.np]
            if len(trees):
                eligible = trees
            doomed = eligible[np.argsort(x[eligible])[: max(1, len(eligible) // 6)]]
            self.h.changeColsBounds(
                len(doomed), doomed, np.zeros(len(doomed)), np.zeros(len(doomed))
            )
            x = self.optimize(deadline)
            if x is None:
                break
        return None


def note(a, tags):
    labels = {
        "merge": "merged inputs",
        "split": "split inputs",
        "redirect": "redirected inputs",
        "oracle": "new integer routing solutions",
        "routes": "independently routed input trees",
        "bridge": "new links between product groups",
        "fold": "captures bypassing their original source",
        "retime": "retimed inputs",
        "graft": "transferred trees",
        "interval": "interval trees",
        "staged": "trees with flexible capture times",
        "recombined": "recombined trees",
        "priced": "new columns",
        "sum": "rewired sums",
        "original": "retiered inputs",
    }
    changes = ", ".join(f"{tags[k]} {v}" for k, v in labels.items() if tags.get(k))
    if not changes:
        changes = "preserved input trees"
    return (
        f"Refit storage and copy trees with {changes}. Modes {a.modes}, seed {a.seed}."
    )


def run(a):
    if not set(a.modes) <= set("zmrstbhgduocfpva"):
        raise ValueError(f"Unknown mode in {a.modes!r}")
    if len(set(a.modes) & set("cfvp")) > 1 or ("a" in a.modes and "f" in a.modes):
        raise ValueError("Choose a single master, f supports fixed sums only")
    if "z" in a.modes and a.modes != "z":
        raise ValueError("Storage-only mode z cannot include other edits")
    t0 = perf_counter()
    c = Library(a.parent.read_text())
    r = load_rent(c, a.rents)
    opts = list(menu(c, r, a.seed, a.limit, a.modes, a.slack))
    if "o" in a.modes:
        from .oracle import generate

        opts = generate(c, opts, r, a.seed, a.raws)
    params = {}
    if "p" in a.modes:
        from .tiercols import TierColumns

        master = TierColumns
    elif "v" in a.modes:
        from .routes import Routes

        master = Routes
        params["raws"] = a.raws
    elif "c" in a.modes:
        from .columns import Columns

        master = Columns
    elif "f" in a.modes:
        from .flow import Flow

        master = Flow
    else:
        master = Pack
    m = master(c, opts, r, a.tol, a.width, a.seed, reroute="a" in a.modes, **params)
    m.cut(m.seed_points)
    m.initialize(getattr(a, "penalty", 0), getattr(a, "warm", "cold"))
    print(
        "started LP",
        round(perf_counter() - t0, 2),
        "s",
        m.h.getNumNz(),
        "nonzeros",
        flush=True,
    )
    x = m.optimize(t0 + a.seconds)
    report = {"options": {k: str(v) for k, v in vars(a).items()}, "history": m.hist}
    if x is not None and ("c" in a.modes or "p" in a.modes):
        x = m.refine(x, t0 + a.seconds, a.steps, "d" in a.modes)
        report["price_rounds"] = m.generation
    if x is not None:
        report["relaxation"] = float(m.cost @ x)
        x = m.rounded(x, t0 + a.seconds)
    if x is not None:
        body, score, tags = m.realize(x)
        path = a.output.with_suffix(".ir")
        path.write_text(body)
        m.emit_prices(x, a.output.with_suffix(".rents"))
        print(score, tags, flush=True)
        if a.submit:
            receipt = submit(
                body, a.parent, "copies", note(a, tags), seconds=perf_counter() - t0
            )
            report["receipt"] = receipt
            print(receipt, flush=True)
        else:
            report["verified"] = core.verify_ir(body)
        report["tags"] = tags
    report["elapsed"] = perf_counter() - t0
    a.output.with_suffix(".json").write_text(json.dumps(report, indent=2) + "\n")
    print("elapsed", report["elapsed"], flush=True)
    return report


def cli():
    p = argparse.ArgumentParser()
    p.add_argument("--parent", type=Path, default=BASE)
    p.add_argument("--rents", type=Path, default=RENTS)
    p.add_argument("--output", type=Path, default=WORK / "first")
    p.add_argument("--modes", default="rts")
    p.add_argument("--width", type=int, default=3)
    p.add_argument("--tol", type=float, default=0)
    p.add_argument("--slack", type=float, default=0)
    p.add_argument("--limit", type=int, default=5)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--steps", type=int, default=8)
    p.add_argument("--raws", type=int, default=32)
    p.add_argument("--penalty", type=float, default=0)
    p.add_argument("--warm", choices=["cold", "dual", "primal"], default="cold")
    p.add_argument("--seconds", type=int, default=120)
    p.add_argument("--submit", action="store_true")
    a = p.parse_args()
    a.output.parent.mkdir(exist_ok=True, parents=True)
    run(a)


if __name__ == "__main__":
    cli()
